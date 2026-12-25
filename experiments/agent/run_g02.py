"""Dedicated G-02 180-run campaign runner (15 tasks x 4 arms x 3 repeats).

Runs on chunge only. Loads the frozen campaign_manifest.json, validates every
SHA-256 identity + git commit + read-only memory snapshot + skills context,
then executes the fixed-seed 45-block balanced order with DeepSeek Flash.

Safety:
  - Real 180-run API launch requires explicit --execute-real-180.
  - --pilot is disabled and can never launch real 180 runs.
  - --dry-run-mock drives the exact same 180-run matrix with MockClient
    scripts and never contacts the real API; results are labelled mock.
  - Actual cost is None unless a real price table is configured; never
    fabricated.

Usage (on chunge):
  source .venv/bin/activate
  python3 experiments/agent/run_g02.py --dry-run-mock
  python3 experiments/agent/run_g02.py --dry-run-mock --resume
  # Only when the lead explicitly authorises the real campaign:
  python3 experiments/agent/run_g02.py --execute-real-180 --resume
"""
import argparse
import contextlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evaluation.evaluators import load_task_oracles  # noqa: E402
from experiments.agent import compare_c6_arms, run_c6_flash_eval as driver  # noqa: E402
from experiments.agent import phase_g_audit as audit  # noqa: E402

G01_ARMS = audit.EXPECTED_ARMS
REPEATS = 3
DEFAULT_MANIFEST = audit.CAMPAIGN_MANIFEST_PATH
DEFAULT_OUT_ROOT = ROOT / "agent-runs" / "g02"
DEFAULT_MOCK_SCRIPTS = ROOT / "agent-runs" / "phase-g-mock" / "mock-scripts"
CAMPAIGN_STATE_FIELDS = ("execution_mode", "campaign_id", "campaign_version",
                         "source_manifest_sha256")


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def allowed_out_roots(manifest, mode):
    """Frozen output roots permitted for this execution mode."""
    block = (manifest.get("mode_identities") or {}).get(mode) or {}
    rels = block.get("permitted_out_roots") or manifest.get("permitted_out_roots") or ()
    return {(ROOT / rel).resolve() for rel in rels}


def append_event(events_path, event):
    events_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp": now_iso(), **event}
    with Path(events_path).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def load_state(path, manifest=None):
    path = Path(path) if path is not None else None
    if path is not None and path.is_file():
        state = json.loads(path.read_text(encoding="utf-8"))
        if manifest is not None:
            audit.check_state_identity(state, manifest)
    else:
        state = {}
    defaults = {
        "completed": [], "failed": [], "invalid": [], "attempts": {},
        "resume_skipped": [], "resume_invalidated": [],
        "cumulative": {"input_tokens": 0, "output_tokens": 0, "actual_cost": None},
        "started_at": state.get("started_at") or now_iso(),
        "updated_at": now_iso(),
    }
    if manifest is not None:
        for key in CAMPAIGN_STATE_FIELDS:
            defaults[key] = manifest[key]
        defaults["mock_mode"] = ("mock_script"
                                 if manifest["execution_mode"] == "mock" else None)
    defaults.update(state)
    return defaults


def save_state(path, state, manifest):
    audit.check_state_identity(state, manifest)
    state["updated_at"] = now_iso()
    return audit.write_json_atomic(path, state)


@contextlib.contextmanager
def gpu_lock(lock_path, enabled=True):
    """Serialize GPU/container work with flock /tmp/weekend-gpu.lock."""
    if not enabled:
        yield False
        return
    try:
        import fcntl
    except ImportError as exc:
        raise SystemExit("flock serialization requires POSIX") from exc
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield True
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def verify_task_order(manifest, task_index, campaign_dir):
    """Deterministically rebuild the 180-entry order and persist task_order.json."""
    expected = audit.build_task_order(
        sorted(task_index), arms=G01_ARMS, repeats=REPEATS,
        seed=manifest["random_seed"])
    if expected != manifest["task_order"]:
        raise SystemExit("FROZEN MANIFEST TASK ORDER MISMATCH: "
                         "manifest order does not match fixed-seed balanced order")
    order_path = Path(campaign_dir) / "task_order.json"
    if order_path.is_file():
        on_disk = json.loads(order_path.read_text(encoding="utf-8"))
        if on_disk != expected:
            raise SystemExit(f"EXISTING task_order.json differs from frozen "
                             f"manifest: {order_path}")
    else:
        audit.write_json_atomic(order_path, expected)
    return expected


def build_arm_contexts(manifest):
    """Resolve frozen read-only snapshot + skills proof for all four arms."""
    snapshot = driver.open_frozen_snapshot(manifest)
    skills_text, skills_names, skills_sha = driver.skill_context()
    if skills_sha != manifest["skills_context_sha256"]:
        raise SystemExit(f"SKILLS CONTEXT SHA MISMATCH: {skills_sha}")
    skills_proof = {"skills_injected": True, "skills_names": skills_names,
                    "skills_context_sha256": skills_sha}
    contexts = {}
    for arm in G01_ARMS:
        condition = driver.ARM_CONFIGS[arm]
        arm_snapshot = snapshot if condition["memory"] == "on" else None
        arm_skills_text = skills_text if condition["skills"] == "context" else ""
        arm_skills_proof = skills_proof if condition["skills"] == "context" else None
        arm_cfg = driver.arm_condition(dict(condition, arm=arm),
                                       arm_snapshot, arm_skills_proof)
        contexts[arm] = {
            "condition": condition, "arm_cfg": arm_cfg,
            "snapshot": arm_snapshot, "skills_text": arm_skills_text,
            "skills_proof": arm_skills_proof,
        }
    return contexts


def build_env(mock_mode):
    env = dict(os.environ)
    if mock_mode:
        env.pop("LLM_API_KEY", None)
    else:
        key = driver.load_secret()
        if not key:
            raise SystemExit("LLM_API_KEY missing: set env or ~/.ioa_llm_key")
        env["LLM_API_KEY"] = key
    env["IOA_VLLM_WORKTREE"] = "/tmp/micro-src"
    env["PYTHONIOENCODING"] = "utf-8"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    return env


def actual_cost_of(report, price_table):
    """Compute real USD cost only from an explicit price table; else None."""
    if not price_table:
        return None
    usage = report.get("llm_usage") or {}
    total = 0.0
    for call in usage.get("calls") or []:
        rates = price_table.get(call.get("model")) or price_table.get("default")
        if not rates:
            continue
        total += (call.get("input_tokens", 0) * rates["input_per_million"]
                  + call.get("output_tokens", 0) * rates["output_per_million"]) / 1e6
    return round(total, 6)


def cost_and_models(report, price_table):
    usage = report.get("llm_usage") or {}
    calls = usage.get("calls") or []
    returned = sorted({c.get("model") for c in calls if c.get("model")})
    return {
        "cost": driver.cost_of(report),
        "model_requested": report.get("model_requested"),
        "model_actual": report.get("model_actual"),
        "llm_usage_models": returned,
        "actual_cost": actual_cost_of(report, price_table),
    }


def budget_violations(cumulative, budget_cfg):
    violations = []
    for key, limit_key in (("input_tokens", "max_total_input_tokens"),
                           ("output_tokens", "max_total_output_tokens")):
        limit = budget_cfg.get(limit_key)
        if limit is not None and cumulative.get(key, 0) > limit:
            violations.append(f"{key}_exceeded_{limit_key}")
    cost_limit = budget_cfg.get("max_total_actual_cost")
    actual = cumulative.get("actual_cost")
    if cost_limit is not None and actual is not None and actual > cost_limit:
        violations.append("actual_cost_exceeded_max_total_actual_cost")
    return violations


def update_heartbeat(campaign_dir, spec, phase, state, attempt):
    payload = {
        "timestamp": now_iso(), "phase": phase, "order_index": spec["index"],
        "block": spec["block"], "run_id": spec["run_id"],
        "task_id": spec["task_id"], "repeat": spec["repeat"],
        "arm": spec["arm"], "attempt": attempt,
        "completed": len(state["completed"]), "failed": len(state["failed"]),
        "invalid": len(state["invalid"]), "pid": os.getpid(),
    }
    audit.write_json_atomic(Path(campaign_dir) / "heartbeat.json", payload)
    audit.write_json_atomic(Path(campaign_dir) / "heartbeat" /
                            (spec["task_id"] + ".json"), payload)
    return payload


def preserve_failure_scene(campaign_dir, task_dir, run_id, attempt):
    dest = (Path(campaign_dir) / "failures" /
            f"{run_id.replace('/', '__')}-attempt{attempt}-"
            f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if Path(task_dir).is_dir():
        shutil.copytree(task_dir, dest, dirs_exist_ok=True)
    return dest


def should_retry(entry, report, attempt, retry_limit):
    if attempt > retry_limit:
        return False
    exit_code = entry.get("exit_code")
    if exit_code not in (0, 1) or report.get("status") == "crashed":
        return True
    failure = str(report.get("failure") or "").lower()
    return any(token in failure for token in
               ("api", "transport", "timeout", "connection", "ratelimit"))


def write_repeat_summary(task_dir, spec, entry, report_info, attempt,
                         mock_mode, mock_script, manifest):
    summary = {
        "campaign_id": manifest["campaign_id"],
        "campaign_version": manifest["campaign_version"],
        "git_commit": manifest["git_commit"],
        "execution_mode": manifest["execution_mode"],
        "source_manifest_sha256": manifest["source_manifest_sha256"],
        "arm_config_sha256": manifest["arm_config_sha256"][spec["arm"]],
        "legacy_version_fields_missing": False,
        "run_id": spec["run_id"], "order_index": spec["index"],
        "block": spec["block"], "task_id": spec["task_id"],
        "repeat": spec["repeat"], "arm": spec["arm"],
        "attempt": attempt, "condition": entry.get("condition"),
        "valid": (entry.get("experiment_audit") or {}).get("valid") is True
                 and entry.get("condition") == spec["arm"],
        "experiment_audit": entry.get("experiment_audit"),
        "evaluation_status": (entry.get("evaluation") or {}).get("evaluation_status"),
        "execution_status": (entry.get("evaluation") or {}).get("execution_status"),
        "score": (entry.get("evaluation") or {}).get("score"),
        "exit_code": entry.get("exit_code"),
        "wall_seconds": entry.get("wall_seconds"),
        "mock_mode": "mock_script" if mock_mode else None,
        "mock_script": str(mock_script) if mock_script else None,
        "evidence_files": audit.required_evidence_files(task_dir, spec["arm"]),
        "timestamp": now_iso(),
        **report_info,
    }
    return audit.write_json_atomic(Path(task_dir) / "repeat_summary.json", summary)


def finalize_comparison(args, manifest, state, task_index, events_path,
                        cumulative, models_seen, mock_mode):
    out_root = Path(args.out_root)
    expected_runs = len(task_index) * len(G01_ARMS) * REPEATS
    payload = {
        "campaign_id": manifest["campaign_id"],
        "campaign_version": manifest["campaign_version"],
        "git_commit": manifest["git_commit"],
        "execution_mode": manifest["execution_mode"],
        "source_manifest_sha256": manifest["source_manifest_sha256"],
        "manifest_sha256": audit.sha256_file(args.manifest),
        "out_root": str(args.out_root),
        "mock_mode": ("DRY_RUN_MOCK_NOT_REAL_API_RESULTS" if mock_mode else None),
        "repeats": REPEATS, "arms": list(G01_ARMS),
        "expected_runs": expected_runs,
        "completed_runs": len(state["completed"]),
        "failed_runs": len(state["failed"]),
        "invalid_runs": len(state["invalid"]),
        "budget": {"cumulative": cumulative,
                   "actual_cost": cumulative.get("actual_cost"),
                   "actual_cost_note": "None unless a real price table is configured"},
        "models": {"requested": manifest["runtime_env"]["model"],
                   "returned": sorted(models_seen)},
        "state": state,
    }
    if len(state["completed"]) != expected_runs or state["failed"]:
        payload["status"] = "incomplete_matrix"
        payload["comparison_error"] = (
            "comparison skipped: completed runs do not cover all 180 cells")
        audit.write_json_atomic(out_root / "G02_RESULTS.json", payload)
        append_event(events_path, {"event": "comparison_skipped",
                                   "reason": "incomplete_matrix"})
        return payload
    try:
        comparison = compare_c6_arms.build_comparison(
            G01_ARMS, repeats=REPEATS, out_root=out_root,
            task_index=task_index, base_arm="base",
            formal=True, manifest=manifest)
    except compare_c6_arms.ComparisonError as exc:
        payload["status"] = "comparison_rejected"
        payload["comparison_error"] = str(exc)
        audit.write_json_atomic(out_root / "G02_RESULTS.json", payload)
        append_event(events_path, {"event": "comparison_rejected",
                                   "error": str(exc)})
        raise SystemExit(f"G02 COMPARISON REJECTED: {exc}") from exc
    payload["status"] = "mock_complete" if mock_mode else "complete"
    payload["comparison"] = comparison
    payload["arms"] = comparison["arms"]
    payload["pairs_vs_base"] = comparison["pairs_vs_base"]
    payload["validation"] = comparison["validation"]
    audit.write_json_atomic(out_root / "G02_RESULTS.json", payload)
    banner = ("**DRY-RUN MOCK REHEARSAL ONLY — NOT REAL FLASH API RESULTS**"
              if mock_mode else "Real DeepSeek Flash campaign")
    lines = ["# G-02 180-run paired campaign results", "",
             f"- {banner}",
             f"- campaign_version: `{manifest['campaign_version']}`",
             f"- git_commit: `{manifest['git_commit']}`",
             f"- repeats: {REPEATS}, arms: {', '.join(G01_ARMS)}, "
             f"tasks: {len(task_index)}, runs: {expected_runs}",
             f"- validation: `{json.dumps(comparison['validation'])}`",
             f"- model requested: `{manifest['runtime_env']['model']}`, "
             f"returned: `{sorted(models_seen)}`",
             f"- actual_cost: `{cumulative.get('actual_cost')}` "
             "(None unless a real price table is configured)", "",
             "| arm | cells | passed | pass% | raw_score mean | "
             "veto_triggered | campaign_version |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for arm in G01_ARMS:
        a = comparison["arms"][arm]
        lines.append(
            f"| {arm} | {a['cells']} | {a['overall']['passed']}/{a['cells']} | "
            f"{a['overall']['pass_rate_pct']} | {a['raw_score_mean']} | "
            f"{a['veto_triggered_count']} | {a['campaign_version']} |")
    lines += ["", "## Pairs vs base", "",
              "| arm | paired | gained | lost | raw Δ mean |",
              "|---|---:|---|---|---:|"]
    for arm, p in comparison["pairs_vs_base"].items():
        lines.append(
            f"| {arm} | {p['paired_cells']} | {len(p['gained_cells'])} | "
            f"{len(p['lost_cells'])} | {p['score_delta_mean']} |")
    (out_root / "G02_RESULTS.md").write_text("\n".join(lines) + "\n",
                                             encoding="utf-8")
    append_event(events_path, {"event": "comparison_completed",
                               "validation": comparison["validation"]})
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-root", type=Path, default=None)
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--dry-run-mock", action="store_true",
                            help="Exact 180-run matrix with MockClient scripts, "
                                 "no real API calls")
    mode_group.add_argument("--execute-real-180", action="store_true",
                            help="Explicit opt-in for real 180-run API campaign "
                                 "(forbidden unless lead authorises)")
    parser.add_argument("--mock-scripts", type=Path, default=DEFAULT_MOCK_SCRIPTS)
    parser.add_argument("--pilot", action="store_true",
                        help="DISABLED: must never launch real 180 API runs")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-runs", type=int, default=None,
                        help="Partial execution cap for diagnostics; "
                             "skips final comparison")
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--retry-limit", type=int, default=None)
    parser.add_argument("--no-flock", action="store_true",
                        help="Skip flock acquisition (unit tests only)")
    if argv is None:
        argv = sys.argv[1:]
    argv = list(argv)
    if "--pilot" in argv:
        raise SystemExit(
            "G-02 --pilot is DISABLED: real 180-run API launch is forbidden "
            "this round; use --dry-run-mock for the offline harness rehearsal")
    if ("--dry-run-mock" not in argv and "--execute-real-180" not in argv
            and "--help" not in argv and "-h" not in argv):
        raise SystemExit(
            "G-02 real 180-run API launch requires explicit --execute-real-180; "
            "this round forbids launching real 180 runs; use --dry-run-mock")
    args = parser.parse_args(argv)
    mock_mode = bool(args.dry_run_mock)
    mode = "mock" if mock_mode else "real"

    full_manifest = audit.load_manifest(args.manifest)
    verdict = audit.validate_manifest(full_manifest, root=ROOT)
    if not verdict["valid"]:
        raise SystemExit("G02 REFUSING TO START: frozen manifest invalid: " +
                         "; ".join(verdict["violations"]))
    manifest = audit.mode_manifest(full_manifest, mode)
    if args.out_root is None:
        args.out_root = ROOT / manifest["out_root"]
    allowed_roots = allowed_out_roots(manifest, mode)
    if Path(args.out_root).resolve() not in allowed_roots:
        raise SystemExit(
            f"{mode.upper()} MODE OUT ROOT NOT PERMITTED: {args.out_root}; "
            f"allowed: {', '.join(sorted(str(r) for r in allowed_roots))}")
    if mock_mode and not args.mock_scripts.is_dir():
        raise SystemExit(f"mock scripts directory missing: {args.mock_scripts}")
    audit.assert_no_mock_contamination(args.out_root, mode, manifest)

    task_index = compare_c6_arms._task_index()
    contexts = build_arm_contexts(manifest)
    events_path = args.out_root / "events.jsonl"
    state_path = args.out_root / "state.json"
    if state_path.is_file() and not args.resume:
        raise SystemExit(f"existing campaign state {state_path}; pass --resume")
    state = load_state(state_path, manifest) if args.resume else load_state(None, manifest)
    order = verify_task_order(manifest, task_index, args.out_root)
    env = build_env(mock_mode)
    save_state(state_path, state, manifest)
    budget_cfg = manifest["budget_config"]
    retry_limit = (args.retry_limit if args.retry_limit is not None
                   else int(budget_cfg.get("runner_retry_limit", 1)))
    backoff = float(budget_cfg.get("runner_retry_backoff_seconds", 5.0))
    oracles = load_task_oracles()
    cumulative = dict(state["cumulative"])

    with gpu_lock(manifest["runtime_env"]["flock"], enabled=not args.no_flock):
        append_event(events_path, {
            "event": "runner_started", "execution_mode": mode,
            "campaign_id": manifest["campaign_id"],
            "source_manifest_sha256": manifest["source_manifest_sha256"],
            "mock_mode": "mock_script" if mock_mode else None,
            "resume": args.resume, "manifest": str(args.manifest),
            "campaign_version": manifest["campaign_version"], "total_runs": len(order)})
        append_event(events_path, {
            "event": "manifest_validated", "valid": True,
            "violations": [], "task_order_runs": len(order),
            "execution_mode": mode,
            "source_manifest_sha256": manifest["source_manifest_sha256"],
            "arm_config_sha256": manifest["arm_config_sha256"]})
        models_seen = set()
        processed = 0
        for spec in order[:args.max_runs]:
            violations = budget_violations(cumulative, budget_cfg)
            if violations:
                append_event(events_path, {"event": "budget_exhausted",
                                           "violations": violations,
                                           "cumulative": cumulative})
                break
            run_id = spec["run_id"]
            arm = spec["arm"]
            ctx = contexts[arm]
            task = task_index[spec["task_id"]]
            task_dir = args.out_root / run_id
            eval_path = task_dir / "evaluation.json"
            attempt = 0
            entry = None

            if args.resume and eval_path.is_file():
                existing = json.loads(eval_path.read_text(encoding="utf-8"))
                verdict = audit.verify_resume_evidence(
                    task_dir, existing, ctx["arm_cfg"], manifest,
                    expected_execution_mode=mode)
                if verdict["valid"]:
                    if run_id not in state["completed"]:
                        state["completed"].append(run_id)
                    if run_id not in state["resume_skipped"]:
                        state["resume_skipped"].append(run_id)
                    if existing.get("condition") == audit.INVALID_CONDITION:
                        if run_id not in state["invalid"]:
                            state["invalid"].append(run_id)
                    else:
                        state["invalid"] = [x for x in state["invalid"] if x != run_id]
                    state["failed"] = [x for x in state["failed"] if x != run_id]
                    save_state(state_path, state, manifest)
                    append_event(events_path, {"event": "resume_skipped",
                                               "run_id": run_id,
                                               "condition": existing.get("condition")})
                    processed += 1
                    continue
                audit.quarantine_invalid_resume(task_dir, existing, verdict["violations"])
                scene = audit.prepare_rerun_dir(
                    task_dir, failure_root=args.out_root / "failures")
                if run_id not in state["resume_invalidated"]:
                    state["resume_invalidated"].append(run_id)
                if run_id not in state["invalid"]:
                    state["invalid"].append(run_id)
                append_event(events_path, {"event": "resume_invalidated",
                                           "run_id": run_id,
                                           "failure_scene": str(scene),
                                           "violations": verdict["violations"]})

            mock_script = (args.mock_scripts / f"{spec['task_id']}.json"
                           if mock_mode else None)
            run_args = argparse.Namespace(
                arm=arm, memory=ctx["condition"]["memory"],
                skills=ctx["condition"]["skills"], repeat=spec["repeat"],
                out_root=args.out_root, llm_config=driver.DEFAULT_LLM,
                mock_script=mock_script, max_iterations=args.max_iterations,
                resume=False, formal=True, manifest=manifest)
            report_info = {}
            for attempt in range(1, retry_limit + 2):
                update_heartbeat(args.out_root, spec, "before_run", state, attempt)
                append_event(events_path, {"event": "run_started",
                                           "run_id": run_id, "attempt": attempt,
                                           "order_index": spec["index"],
                                           "block": spec["block"], "arm": arm})
                entry = driver.run_one(
                    task, oracles[spec["task_id"]], run_args,
                    ctx["skills_text"], ctx["skills_proof"], env,
                    ctx["snapshot"], ctx["arm_cfg"])
                report_path = task_dir / "report.json"
                report = (json.loads(report_path.read_text(encoding="utf-8"))
                          if report_path.is_file() else {"status": "crashed"})
                report_info = cost_and_models(report, budget_cfg.get("price_table"))
                for model in report_info["llm_usage_models"] + [
                        report_info["model_requested"], report_info["model_actual"]]:
                    if model:
                        models_seen.add(model)
                write_repeat_summary(task_dir, spec, entry, report_info, attempt,
                                     mock_mode, mock_script, manifest)
                update_heartbeat(args.out_root, spec, "after_run", state, attempt)
                if should_retry(entry, report, attempt, retry_limit):
                    scene = preserve_failure_scene(args.out_root, task_dir,
                                                   run_id, attempt)
                    append_event(events_path, {"event": "retry_scheduled",
                                               "run_id": run_id,
                                               "attempt": attempt,
                                               "failure_scene": str(scene)})
                    time.sleep(backoff)
                    continue
                break

            if entry is None or not eval_path.is_file():
                if run_id not in state["failed"]:
                    state["failed"].append(run_id)
                append_event(events_path, {"event": "run_failed",
                                           "run_id": run_id})
            else:
                if run_id not in state["completed"]:
                    state["completed"].append(run_id)
                state["attempts"][run_id] = attempt
                if (entry.get("condition") == audit.INVALID_CONDITION
                        or not (entry.get("experiment_audit") or {}).get("valid")):
                    if run_id not in state["invalid"]:
                        state["invalid"].append(run_id)
                else:
                    state["invalid"] = [x for x in state["invalid"] if x != run_id]
                if report_info.get("model_requested") != report_info.get("model_actual"):
                    append_event(events_path, {
                        "event": "model_mismatch", "run_id": run_id,
                        "model_requested": report_info.get("model_requested"),
                        "model_actual": report_info.get("model_actual")})
            cumulative["input_tokens"] += int(report_info.get("cost", {}).get(
                "input_tokens") or 0)
            cumulative["output_tokens"] += int(report_info.get("cost", {}).get(
                "output_tokens") or 0)
            if budget_cfg.get("price_table") and report_info.get("actual_cost") is not None:
                cumulative["actual_cost"] = round(
                    (cumulative.get("actual_cost") or 0.0)
                    + report_info["actual_cost"], 6)
            state["cumulative"] = cumulative
            if run_id in state["failed"] and run_id in state["completed"]:
                state["failed"].remove(run_id)
            save_state(state_path, state, manifest)
            append_event(events_path, {
                "event": "run_finished", "run_id": run_id, "attempt": attempt,
                "condition": (entry or {}).get("condition"),
                "evaluation_status": ((entry or {}).get("evaluation") or {})
                                     .get("evaluation_status"),
                "score": ((entry or {}).get("evaluation") or {}).get("score"),
                "model_requested": report_info.get("model_requested"),
                "model_actual": report_info.get("model_actual"),
                "actual_cost": report_info.get("actual_cost")})
            processed += 1

        if args.max_runs is None or processed >= len(order):
            finalize_comparison(args, manifest, state, task_index, events_path,
                                cumulative, models_seen, mock_mode)
        else:
            append_event(events_path, {"event": "comparison_skipped",
                                       "reason": "max_runs_partial"})
        append_event(events_path, {
            "event": "runner_finished", "completed": len(state["completed"]),
            "failed": len(state["failed"]), "invalid": len(state["invalid"]),
            "cumulative": cumulative})
    return 1 if state["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

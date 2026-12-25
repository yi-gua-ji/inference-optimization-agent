"""Dedicated G-02 180-run campaign runner (15 tasks x 4 arms x 3 repeats).

Runs on chunge only. Loads the frozen campaign_manifest.json, validates every
SHA-256 identity + live source_manifest.json + read-only memory snapshot +
skills context, then executes the fixed-seed 45-block balanced order.

Safety:
  - --dry-run-mock and --execute-real-180 are strictly mutually exclusive.
  - --pilot is disabled and can never launch real 180 runs.
  - Every attempt runs in a clean independent attempt-<id> directory; the
    failed scene is preserved immutably and never reused.
  - Every attempt is appended immediately to attempt_ledger.json; cumulative
    budget is rebuilt from that immutable ledger on resume (including failures).
  - Formal Real mode forbids --no-flock and all frozen-policy overrides,
    reserves per-run budget before launch, pauses on auth / reservation /
    repeated infrastructure failures, and gates COMPLETED on 180 valid runs,
    45 paired blocks, strict comparison and zero contamination.
  - Actual cost is None unless a real price table is configured; never
    fabricated.

Usage (on chunge):
  source .venv/bin/activate
  python3 experiments/agent/run_g02.py --dry-run-mock
  python3 experiments/agent/run_g02.py --dry-run-mock --resume
  # Only when the lead explicitly authorises the real campaign:
  python3 experiments/agent/run_g02.py --execute-real-180
  python3 experiments/agent/run_g02.py --execute-real-180 --status-only
  python3 experiments/agent/run_g02.py --execute-real-180 --pause
  python3 experiments/agent/run_g02.py --execute-real-180 --resume
"""
import argparse
import contextlib
import json
import os
import re
import shutil
import sys
import threading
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
LEDGER_FIELDS = ("input_tokens", "output_tokens", "llm_calls", "tool_calls",
                 "wall_seconds", "actual_cost")
AUTH_MARKERS = ("401", "403", "unauthorized", "authentication",
                "invalid_api_key", "auth_failure", "permission_denied",
                "insufficient_balance", "insufficient_quota")
INFRA_MARKERS = ("api", "transport", "timeout", "connection", "ratelimit",
                 "rate_limit", "5xx", "server_error", "crashed")
FORBIDDEN_ATTEMPT_FILES = ("trace.jsonl", "report.json", "evaluation.json",
                           "budget.json", "memory_retrieval_audit.json",
                           "repeat_summary.json", "skills_injection_proof.json")
FROZEN_OVERRIDE_FLAGS = ("budget_override", "policy_override", "prompt_override")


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


# ---------------------------------------------------------------------------
# P0-3: clean per-attempt directories and immutable attempt ledger
# ---------------------------------------------------------------------------

def next_attempt_id(run_dir, attempt_number):
    """Allocate a never-reused attempt-<id> under a cell's run_dir."""
    run_dir = Path(run_dir)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    candidate = run_dir / f"attempt-{attempt_number:04d}"
    if not candidate.exists():
        return f"attempt-{attempt_number:04d}", candidate
    candidate = run_dir / f"attempt-{attempt_number:04d}-{stamp}"
    if candidate.exists():
        candidate = run_dir / f"attempt-{attempt_number:04d}-{stamp}-{os.getpid()}"
    return candidate.name, candidate


def assert_clean_attempt_dir(task_dir):
    """Refuse to launch into any directory holding inherited attempt evidence."""
    task_dir = Path(task_dir)
    if task_dir.exists():
        inherited = [p.name for p in task_dir.iterdir()]
        if inherited or any((task_dir / name).exists() for name in FORBIDDEN_ATTEMPT_FILES):
            raise SystemExit(f"ATTEMPT DIR NOT CLEAN — refusing inherited evidence: "
                             f"{task_dir} contains {sorted(inherited)}")
    return task_dir


def promote_selected_attempt(run_dir, task_dir, spec, entry, report_info,
                             attempt, attempt_id, mock_mode, mock_script,
                             manifest):
    """Copy ONLY the selected attempt's evidence to the canonical cell dir."""
    run_dir, task_dir = Path(run_dir), Path(task_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(task_dir.iterdir()):
        if item.is_file():
            shutil.copy2(item, run_dir / item.name)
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
        "attempt": attempt, "attempt_id": attempt_id,
        "attempt_dir": str(task_dir),
        "condition": entry.get("condition"),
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
    return audit.write_json_atomic(run_dir / "repeat_summary.json", summary)


def attempt_ledger_path(out_root):
    return Path(out_root) / "attempt_ledger.json"


def append_attempt_ledger(out_root, record, manifest, events_path=None):
    """Append one immutable per-attempt accounting entry immediately."""
    entry = dict(record)
    for key in ("timestamp", "campaign_id", "campaign_version", "execution_mode",
                "source_manifest_sha256", "run_id", "attempt_id"):
        if entry.get(key) is None:
            raise SystemExit(f"ATTEMPT LEDGER INCOMPLETE: missing {key}")
    audit.check_state_identity(entry, manifest)
    for field in LEDGER_FIELDS:
        entry.setdefault(field, None)
    entry.setdefault("status", "unknown")
    entry.setdefault("failure_reason", None)
    path = attempt_ledger_path(out_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    if events_path is not None:
        append_event(events_path, {"event": "attempt_ledger_appended",
                                   "run_id": entry["run_id"],
                                   "attempt_id": entry["attempt_id"],
                                   "input_tokens": entry["input_tokens"],
                                   "output_tokens": entry["output_tokens"],
                                   "failure_reason": entry["failure_reason"]})
    return entry


def read_attempt_ledger(out_root, manifest=None):
    """Read all immutable attempt ledger entries; reject identity drift."""
    path = attempt_ledger_path(out_root)
    if not path.is_file():
        return []
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if manifest is not None:
            audit.check_state_identity(entry, manifest)
        entries.append(entry)
    return entries


def rebuild_cumulative_from_ledger(entries):
    """Rebuild cumulative budget from ALL attempts (including failures)."""
    cumulative = {key: 0 for key in LEDGER_FIELDS}
    known_costs = []
    for entry in entries:
        for key in ("input_tokens", "output_tokens", "llm_calls", "tool_calls",
                    "wall_seconds"):
            value = entry.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                cumulative[key] += value
        if entry.get("actual_cost") is not None:
            known_costs.append(float(entry["actual_cost"]))
    cumulative["input_tokens"] = int(cumulative["input_tokens"])
    cumulative["output_tokens"] = int(cumulative["output_tokens"])
    cumulative["llm_calls"] = int(cumulative["llm_calls"])
    cumulative["tool_calls"] = int(cumulative["tool_calls"])
    cumulative["wall_seconds"] = round(cumulative["wall_seconds"], 3)
    cumulative["actual_cost"] = round(sum(known_costs), 6) if known_costs else None
    cumulative["attempt_count"] = len(entries)
    return cumulative


def validate_ledger_budget(cumulative, budget_cfg):
    violations = []
    for key, limit_key in (("input_tokens", "max_total_input_tokens"),
                           ("output_tokens", "max_total_output_tokens"),
                           ("wall_seconds", "max_total_wall_seconds")):
        limit = budget_cfg.get(limit_key)
        if limit is not None and cumulative.get(key, 0) > limit:
            violations.append(f"{key}_exceeded_{limit_key}")
    cost_limit = budget_cfg.get("max_total_actual_cost")
    actual = cumulative.get("actual_cost")
    if cost_limit is not None and actual is not None and actual > cost_limit:
        violations.append("actual_cost_exceeded_max_total_actual_cost")
    return violations


def reservation_violations(cumulative, remaining_runs, budget_cfg):
    """Reserve conservative per-run input/output/wall before the next launch."""
    violations = []
    for key, limit_key, reserve_key in (
            ("input_tokens", "max_total_input_tokens",
             "reserve_input_tokens_per_run"),
            ("output_tokens", "max_total_output_tokens",
             "reserve_output_tokens_per_run"),
            ("wall_seconds", "max_total_wall_seconds",
             "reserve_wall_seconds_per_run")):
        limit = budget_cfg.get(limit_key)
        reserve = budget_cfg.get(reserve_key)
        if limit is None or reserve is None:
            continue
        projected = cumulative.get(key, 0) + remaining_runs * reserve
        if projected > limit:
            violations.append(f"reservation_insufficient_{key}: "
                              f"projected={projected} limit={limit}"
                              f" remaining={remaining_runs} reserve={reserve}")
    if budget_cfg.get("price_table") is None:
        violations = [v for v in violations if not v.startswith("actual_cost")]
    return violations


def classify_attempt_failure(entry, report):
    """Return (failure_reason, is_auth_failure, is_infra_failure)."""
    exit_code = entry.get("exit_code")
    status = str(report.get("status") or "")
    text = " ".join(str(report.get(key) or "") for key in
                    ("failure", "error", "stderr_tail", "final_summary")).lower()
    combined = f"{status.lower()} {text}"
    is_auth = any(marker in combined for marker in AUTH_MARKERS)
    failure = str(report.get("failure") or "").lower()
    is_infra = (exit_code not in (0, 1) or status == "crashed"
                or any(marker in combined for marker in INFRA_MARKERS)
                or any(token in failure for token in
                       ("api", "transport", "timeout", "connection", "ratelimit")))
    if is_auth:
        return "auth_failure", True, True
    if is_infra:
        return ("infrastructure_failure:" + (status or f"exit_{exit_code}")
                if status or exit_code not in (0, 1) else "infrastructure_failure",
                False, True)
    return None, False, False


def consecutive_infra_failures(entries):
    """Count trailing failed attempts from the immutable ledger."""
    count = 0
    for entry in reversed(entries):
        reason = str(entry.get("failure_reason") or "")
        if reason and (reason.startswith("infrastructure_failure")
                       or reason == "auth_failure"):
            count += 1
        else:
            break
    return count


# ---------------------------------------------------------------------------
# Independent 60-second heartbeat during a task run
# ---------------------------------------------------------------------------

def update_heartbeat(campaign_dir, spec, phase, state, attempt, extra=None):
    payload = {
        "timestamp": now_iso(), "phase": phase, "order_index": spec["index"],
        "block": spec["block"], "run_id": spec["run_id"],
        "task_id": spec["task_id"], "repeat": spec["repeat"],
        "arm": spec["arm"], "attempt": attempt,
        "completed": len(state["completed"]), "failed": len(state["failed"]),
        "invalid": len(state["invalid"]), "pid": os.getpid(),
    }
    if extra:
        payload.update(extra)
    audit.write_json_atomic(Path(campaign_dir) / "heartbeat.json", payload)
    audit.write_json_atomic(Path(campaign_dir) / "heartbeat_live.json", payload)
    audit.write_json_atomic(Path(campaign_dir) / "heartbeat" /
                            (spec["task_id"] + ".json"), payload)
    return payload


def start_heartbeat_thread(campaign_dir, spec, state, attempt, interval=60.0):
    """Update heartbeat_live.json every `interval` seconds while a run executes."""
    stop = threading.Event()
    started = time.monotonic()
    first = {"timestamp": now_iso(), "phase": "during_run",
             "order_index": spec["index"], "block": spec["block"],
             "run_id": spec["run_id"], "task_id": spec["task_id"],
             "repeat": spec["repeat"], "arm": spec["arm"],
             "attempt": attempt, "pid": os.getpid(),
             "elapsed_seconds": 0.0}
    audit.write_json_atomic(Path(campaign_dir) / "heartbeat_live.json", first)

    def loop():
        while not stop.wait(interval):
            payload = dict(first)
            payload.update({"timestamp": now_iso(),
                            "elapsed_seconds": round(time.monotonic() - started, 2),
                            "completed": len(state["completed"]),
                            "failed": len(state["failed"]),
                            "invalid": len(state["invalid"])})
            audit.write_json_atomic(Path(campaign_dir) / "heartbeat_live.json",
                                    payload)

    thread = threading.Thread(target=loop, name="g02-heartbeat", daemon=True)
    thread.start()
    return thread, stop


def preserve_failure_scene(campaign_dir, task_dir, run_id, attempt_id):
    """Copy a failed attempt immutably; never overwrite or mutate the scene."""
    dest = (Path(campaign_dir) / "failures" /
            f"{run_id.replace('/', '__')}-{attempt_id}-"
            f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if Path(task_dir).is_dir():
        shutil.copytree(task_dir, dest, dirs_exist_ok=False)
    return dest


def should_retry(entry, report, attempt, retry_limit, is_infra=False):
    if attempt > retry_limit:
        return False
    exit_code = entry.get("exit_code")
    if exit_code not in (0, 1) or report.get("status") == "crashed":
        return True
    failure = str(report.get("failure") or "").lower()
    return is_infra or any(token in failure for token in
                           ("api", "transport", "timeout", "connection", "ratelimit"))


# ---------------------------------------------------------------------------
# Long-run safeguards and COMPLETED gate
# ---------------------------------------------------------------------------

def validate_real_cli(args, budget_cfg, mode):
    """Formal CLI cannot override frozen policy/budget/prompt or skip flock."""
    for flag in FROZEN_OVERRIDE_FLAGS:
        if getattr(args, flag, False):
            raise SystemExit(
                f"FROZEN POLICY OVERRIDE REJECTED: --{flag.replace('_', '-')} "
                "requires a new frozen manifest")
    if mode != "real":
        return
    if args.no_flock:
        raise SystemExit("REAL MODE FORBIDS --no-flock: flock serialization required")
    if args.max_runs is not None:
        raise SystemExit("REAL MODE FORBIDS --max-runs: frozen 180-run matrix only")
    if args.max_iterations != 3:
        raise SystemExit("REAL MODE FORBIDS --max-iterations override: frozen policy")
    retry_default = int(budget_cfg.get("runner_retry_limit", 1))
    if args.retry_limit is not None and args.retry_limit != retry_default:
        raise SystemExit("REAL MODE FORBIDS --retry-limit override: frozen policy")
    if args.mock_scripts != DEFAULT_MOCK_SCRIPTS:
        raise SystemExit("REAL MODE FORBIDS --mock-scripts")


def read_pause_flag(out_root):
    path = Path(out_root) / "pause.flag"
    return path.is_file()


def write_pause_state(out_root, reason, details=None):
    payload = {"timestamp": now_iso(), "status": "PAUSED", "reason": reason,
               "details": details or {}}
    audit.write_json_atomic(Path(out_root) / "pause_state.json", payload)
    return payload


def completion_gate(manifest, state, task_index, comparison, cumulative,
                    events_path, ledger, mode):
    """Strict COMPLETED gate; every listed condition must hold."""
    violations = []
    expected_runs = len(task_index) * len(G01_ARMS) * REPEATS
    completed = set(state["completed"])
    invalid = set(state["invalid"])
    failed = set(state["failed"])
    if len(completed) != expected_runs:
        violations.append(f"completed_runs_{len(completed)}_of_{expected_runs}")
    if invalid:
        violations.append(f"invalid_experiment_runs_{len(invalid)}")
    if failed:
        violations.append(f"failed_runs_{len(failed)}")
    if completed & invalid or completed & failed:
        violations.append("overlapping_completed_invalid_or_failed")
    blocks_complete = 0
    for block in range(45):
        cells = [spec for spec in manifest["task_order"] if spec["block"] == block]
        if len(cells) == len(G01_ARMS) and all(c["run_id"] in completed for c in cells):
            blocks_complete += 1
    if blocks_complete != 45:
        violations.append(f"complete_paired_blocks_{blocks_complete}_of_45")
    if comparison is None:
        violations.append("strict_comparison_missing")
    else:
        validation = comparison.get("validation") or {}
        for key in ("strict_pairing", "version_check", "execution_mode_check"):
            if validation.get(key) != ("passed" if key != "version_check" else "clean"):
                violations.append(f"comparison_{key}_{validation.get(key)}")
        for key in ("duplicates", "missing_cells", "extra_cells", "bad_records",
                    "path_mismatches", "contamination", "invalid_count"):
            if comparison.get(key, validation.get(key, 0)):
                violations.append(f"comparison_{key}_nonzero")
        if comparison.get("invalid_experiment_runs") and any(
                comparison["invalid_experiment_runs"].values()):
            violations.append("comparison_invalid_experiment_runs_nonzero")
    identity_errors = []
    if events_path.is_file():
        for line in events_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("event") in ("identity_mismatch",
                                      "identity_violation",
                                      "comparison_rejected"):
                identity_errors.append(event)
    if identity_errors:
        violations.append(f"identity_errors_{len(identity_errors)}")
    contamination = []
    if mode == "real":
        for entry in ledger:
            if entry.get("execution_mode") != "real":
                contamination.append("ledger_non_real_execution_mode")
            if entry.get("mock_mode") is not None or entry.get("mock_script") is not None:
                contamination.append("ledger_mock_evidence")
        if any(marker in json.dumps(comparison or {}, ensure_ascii=False,
                                    default=str)
               for marker in ("mock-model", "DRY_RUN_MOCK_NOT_REAL_API_RESULTS")):
            contamination.append("comparison_mock_marker")
    else:
        for entry in ledger:
            if entry.get("execution_mode") != "mock":
                contamination.append("ledger_non_mock_execution_mode")
    if contamination:
        violations.append("mock_contamination_" +
                           "_".join(sorted(set(contamination))[:5]))
    ledger_run_ids = {e.get("run_id") for e in ledger}
    missing_ledger = sorted({spec["run_id"] for spec in manifest["task_order"]}
                            - ledger_run_ids)
    if missing_ledger:
        violations.append(f"missing_attempt_ledger_{len(missing_ledger)}")
    rebuilt = rebuild_cumulative_from_ledger(ledger)
    for key in ("input_tokens", "output_tokens", "llm_calls", "tool_calls"):
        if rebuilt.get(key) != cumulative.get(key):
            violations.append(f"cumulative_ledger_mismatch_{key}")
    status = ("COMPLETED" if mode == "real" else "MOCK_COMPLETED") if not violations \
        else ("REJECTED" if len(completed) == expected_runs else "INCOMPLETE")
    return {"status": status, "valid": not violations, "violations": violations,
            "completed_runs": len(completed), "invalid_runs": len(invalid),
            "failed_runs": len(failed), "complete_paired_blocks": blocks_complete,
            "identity_errors": len(identity_errors),
            "mock_contamination": len(contamination),
            "attempt_ledger_entries": len(ledger),
            "cumulative": cumulative}


def finalize_comparison(args, manifest, state, task_index, events_path,
                        cumulative, models_seen, mock_mode, ledger):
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
    if len(state["completed"]) != expected_runs or state["failed"] or state["invalid"]:
        gate = completion_gate(manifest, state, task_index, None, cumulative,
                               events_path, ledger, manifest["execution_mode"])
        payload["status"] = gate["status"]
        payload["completion_gate"] = gate
        payload["comparison_error"] = (
            "comparison skipped: completed runs do not cover all 180 valid cells")
        audit.write_json_atomic(out_root / "G02_RESULTS.json", payload)
        append_event(events_path, {"event": "comparison_skipped",
                                   "reason": "incomplete_matrix",
                                   "gate_violations": gate["violations"]})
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
    gate = completion_gate(manifest, state, task_index, comparison, cumulative,
                           events_path, ledger, manifest["execution_mode"])
    payload["status"] = gate["status"]
    payload["completion_gate"] = gate
    payload["comparison"] = comparison
    payload["arms"] = comparison["arms"]
    payload["pairs_vs_base"] = comparison["pairs_vs_base"]
    payload["validation"] = comparison["validation"]
    audit.write_json_atomic(out_root / "G02_RESULTS.json", payload)
    banner = ("**DRY-RUN MOCK REHEARSAL ONLY — NOT REAL FLASH API RESULTS**"
              if mock_mode else "Real DeepSeek Flash campaign")
    lines = ["# G-02 180-run paired campaign results", "",
             f"- {banner}",
             f"- campaign_id: `{manifest['campaign_id']}`",
             f"- execution_mode: `{manifest['execution_mode']}`",
             f"- source_manifest_sha256: `{manifest['source_manifest_sha256']}`",
             f"- campaign_version: `{manifest['campaign_version']}`",
             f"- git_commit: `{manifest['git_commit']}`",
             f"- status: `{gate['status']}`",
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
                               "validation": comparison["validation"],
                               "completion_status": gate["status"]})
    return payload


def read_only_status(args, full_manifest, manifest, mode):
    """Read-only preflight/status check: validates identity, state and ledger."""
    out_root = Path(args.out_root)
    verdict = audit.validate_manifest(full_manifest, root=ROOT)
    state_path = out_root / "state.json"
    state = load_state(state_path, manifest) if state_path.is_file() else {}
    ledger = read_attempt_ledger(out_root, manifest)
    cumulative = rebuild_cumulative_from_ledger(ledger)
    budget_cfg = manifest["budget_config"]
    order = audit.build_task_order(sorted(compare_c6_arms._task_index()),
                                   arms=G01_ARMS, repeats=REPEATS,
                                   seed=manifest["random_seed"])
    remaining = sum(1 for spec in order
                    if spec["run_id"] not in set(state.get("completed") or []))
    return {
        "status": "READ_ONLY_PREFLIGHT",
        "execution_mode": mode,
        "campaign_id": manifest["campaign_id"],
        "campaign_version": manifest["campaign_version"],
        "out_root": str(out_root),
        "source_manifest_sha256": manifest["source_manifest_sha256"],
        "manifest_valid": verdict["valid"],
        "manifest_violations": verdict["violations"],
        "git_head": verdict["git_head"],
        "state_present": state_path.is_file(),
        "state_identity_valid": bool(state),
        "pause_flag": read_pause_flag(out_root),
        "completed": len(state.get("completed") or []),
        "failed": len(state.get("failed") or []),
        "invalid": len(state.get("invalid") or []),
        "remaining_runs": remaining,
        "attempt_ledger_entries": len(ledger),
        "cumulative": cumulative,
        "budget_violations": validate_ledger_budget(cumulative, budget_cfg),
        "reservation_violations": reservation_violations(
            cumulative, remaining, budget_cfg),
        "budget_defaults": {
            key: budget_cfg.get(key) for key in (
                "max_total_input_tokens", "max_total_output_tokens",
                "max_total_wall_seconds", "reserve_input_tokens_per_run",
                "reserve_output_tokens_per_run", "reserve_wall_seconds_per_run",
                "heartbeat_interval_seconds", "max_total_actual_cost",
                "price_table")},
    }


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
                        help="Mock diagnostics only; skips final comparison")
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--retry-limit", type=int, default=None)
    parser.add_argument("--no-flock", action="store_true",
                        help="Skip flock acquisition (unit tests only)")
    parser.add_argument("--status-only", action="store_true",
                        help="Read-only identity/state/ledger preflight; no writes")
    parser.add_argument("--pause", action="store_true",
                        help="Write pause.flag safely; no API/GPU/state changes")
    parser.add_argument("--allow-partial", action="store_true",
                        help="Mock diagnostics only: allow 0 exit on --max-runs")
    for flag in FROZEN_OVERRIDE_FLAGS:
        parser.add_argument("--" + flag.replace("_", "-"), action="store_true",
                            help="Rejected: frozen policy requires a new manifest")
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
    budget_cfg = manifest["budget_config"]
    validate_real_cli(args, budget_cfg, mode)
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
    if args.status_only:
        print(json.dumps(read_only_status(args, full_manifest, manifest, mode),
                         indent=2, ensure_ascii=False))
        return 0
    if args.pause:
        pause_payload = {"timestamp": now_iso(), "execution_mode": mode,
                         "campaign_id": manifest["campaign_id"],
                         "source_manifest_sha256": manifest["source_manifest_sha256"],
                         "reason": "operator_safe_pause"}
        audit.write_json_atomic(Path(args.out_root) / "pause.flag", pause_payload)
        print(json.dumps({"status": "PAUSE_FLAG_WRITTEN",
                          "pause_flag": str(Path(args.out_root) / "pause.flag")}))
        return 0

    task_index = compare_c6_arms._task_index()
    contexts = build_arm_contexts(manifest)
    events_path = args.out_root / "events.jsonl"
    state_path = args.out_root / "state.json"
    if state_path.is_file() and not args.resume:
        raise SystemExit(f"existing campaign state {state_path}; pass --resume")
    state = load_state(state_path, manifest) if args.resume else load_state(None, manifest)
    order = verify_task_order(manifest, task_index, args.out_root)
    ledger = read_attempt_ledger(args.out_root, manifest)
    cumulative = rebuild_cumulative_from_ledger(ledger)
    state["cumulative"] = cumulative
    env = build_env(mock_mode)
    save_state(state_path, state, manifest)
    retry_limit = (args.retry_limit if args.retry_limit is not None
                   else int(budget_cfg.get("runner_retry_limit", 1)))
    backoff = float(budget_cfg.get("runner_retry_backoff_seconds", 5.0))
    heartbeat_interval = float(budget_cfg.get("heartbeat_interval_seconds", 60.0))
    oracles = load_task_oracles()

    with gpu_lock(manifest["runtime_env"]["flock"], enabled=not args.no_flock):
        append_event(events_path, {
            "event": "runner_started", "execution_mode": mode,
            "campaign_id": manifest["campaign_id"],
            "source_manifest_sha256": manifest["source_manifest_sha256"],
            "mock_mode": "mock_script" if mock_mode else None,
            "resume": args.resume, "manifest": str(args.manifest),
            "campaign_version": manifest["campaign_version"], "total_runs": len(order),
            "ledger_entries": len(ledger), "cumulative": cumulative})
        append_event(events_path, {
            "event": "manifest_validated", "valid": True,
            "violations": [], "task_order_runs": len(order),
            "execution_mode": mode,
            "source_manifest_sha256": manifest["source_manifest_sha256"],
            "arm_config_sha256": manifest["arm_config_sha256"]})
        models_seen = set()
        processed = 0
        pause_reason = None
        for spec in order[:args.max_runs]:
            # Re-validate critical source files before each task launch.
            live_verdict = audit.validate_manifest(full_manifest, root=ROOT)
            if not live_verdict["valid"]:
                raise SystemExit(
                    "SOURCE MANIFEST DRIFT BEFORE LAUNCH: " +
                    "; ".join(live_verdict["violations"][:10]))
            if read_pause_flag(args.out_root):
                pause_reason = "operator_pause_flag"
                write_pause_state(args.out_root, pause_reason,
                                  {"run_id": spec["run_id"]})
                append_event(events_path, {"event": "paused_by_operator",
                                           "run_id": spec["run_id"]})
                break
            violations = validate_ledger_budget(cumulative, budget_cfg)
            unfinished = sum(1 for s in order
                             if s["run_id"] not in set(state["completed"]))
            violations += reservation_violations(cumulative, unfinished, budget_cfg)
            if violations:
                pause_reason = "budget_exhausted_or_reservation_insufficient"
                write_pause_state(args.out_root, pause_reason,
                                  {"violations": violations,
                                   "cumulative": cumulative})
                append_event(events_path, {"event": "budget_exhausted",
                                           "violations": violations,
                                           "cumulative": cumulative})
                break
            run_id = spec["run_id"]
            arm = spec["arm"]
            ctx = contexts[arm]
            task = task_index[spec["task_id"]]
            run_dir = args.out_root / run_id
            eval_path = run_dir / "evaluation.json"
            attempt = 0
            entry = None

            if args.resume and eval_path.is_file():
                existing = json.loads(eval_path.read_text(encoding="utf-8"))
                verdict = audit.verify_resume_evidence(
                    run_dir, existing, ctx["arm_cfg"], manifest,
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
                    state["cumulative"] = cumulative
                    save_state(state_path, state, manifest)
                    append_event(events_path, {"event": "resume_skipped",
                                               "run_id": run_id,
                                               "condition": existing.get("condition")})
                    processed += 1
                    continue
                audit.quarantine_invalid_resume(run_dir, existing, verdict["violations"])
                scene = audit.prepare_rerun_dir(
                    run_dir, failure_root=args.out_root / "failures")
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
            report_info = {}
            selected_dir = None
            selected_attempt_id = None
            for attempt in range(1, retry_limit + 2):
                attempt_id, task_dir = next_attempt_id(run_dir, attempt)
                assert_clean_attempt_dir(task_dir)
                run_args = argparse.Namespace(
                    arm=arm, memory=ctx["condition"]["memory"],
                    skills=ctx["condition"]["skills"], repeat=spec["repeat"],
                    out_root=args.out_root, llm_config=driver.DEFAULT_LLM,
                    mock_script=mock_script, max_iterations=args.max_iterations,
                    resume=False, formal=True, manifest=manifest,
                    attempt_dir=task_dir, attempt_id=attempt_id)
                update_heartbeat(args.out_root, spec, "before_run", state, attempt,
                                 {"attempt_id": attempt_id})
                append_event(events_path, {"event": "run_started",
                                           "run_id": run_id, "attempt": attempt,
                                           "attempt_id": attempt_id,
                                           "attempt_dir": str(task_dir),
                                           "order_index": spec["index"],
                                           "block": spec["block"], "arm": arm})
                hb_thread, hb_stop = start_heartbeat_thread(
                    args.out_root, spec, state, attempt, heartbeat_interval)
                try:
                    entry = driver.run_one(
                        task, oracles[spec["task_id"]], run_args,
                        ctx["skills_text"], ctx["skills_proof"], env,
                        ctx["snapshot"], ctx["arm_cfg"], attempt_dir=task_dir)
                finally:
                    hb_stop.set()
                    hb_thread.join(timeout=1.0)
                report_path = task_dir / "report.json"
                report = (json.loads(report_path.read_text(encoding="utf-8"))
                          if report_path.is_file() else {"status": "crashed"})
                report_info = cost_and_models(report, budget_cfg.get("price_table"))
                for model in report_info["llm_usage_models"] + [
                        report_info["model_requested"], report_info["model_actual"]]:
                    if model:
                        models_seen.add(model)
                cost = report_info["cost"] or {}
                failure_reason, is_auth, is_infra = classify_attempt_failure(
                    entry, report)
                write_json = audit.write_json_atomic(
                    task_dir / "repeat_summary.json", {
                        "campaign_id": manifest["campaign_id"],
                        "campaign_version": manifest["campaign_version"],
                        "execution_mode": manifest["execution_mode"],
                        "source_manifest_sha256": manifest["source_manifest_sha256"],
                        "run_id": run_id, "attempt": attempt,
                        "attempt_id": attempt_id,
                        "condition": (entry or {}).get("condition"),
                        "mock_mode": "mock_script" if mock_mode else None,
                        "failure_reason": failure_reason,
                        **report_info,
                    })
                append_attempt_ledger(args.out_root, {
                    "timestamp": now_iso(),
                    "campaign_id": manifest["campaign_id"],
                    "campaign_version": manifest["campaign_version"],
                    "execution_mode": manifest["execution_mode"],
                    "source_manifest_sha256": manifest["source_manifest_sha256"],
                    "run_id": run_id, "order_index": spec["index"],
                    "block": spec["block"], "arm": arm, "task_id": spec["task_id"],
                    "repeat": spec["repeat"], "attempt": attempt,
                    "attempt_id": attempt_id, "attempt_dir": str(task_dir),
                    "input_tokens": int(cost.get("input_tokens") or 0),
                    "output_tokens": int(cost.get("output_tokens") or 0),
                    "llm_calls": int(cost.get("llm_calls") or 0),
                    "tool_calls": int(cost.get("tool_calls") or 0),
                    "wall_seconds": float(entry.get("wall_seconds")
                                          or cost.get("elapsed_seconds") or 0.0),
                    "actual_cost": report_info["actual_cost"],
                    "model_requested": report_info["model_requested"],
                    "model_actual": report_info["model_actual"],
                    "failure_reason": failure_reason,
                    "status": (entry or {}).get("condition")
                              or (report.get("status") or "crashed"),
                }, manifest, events_path)
                ledger = read_attempt_ledger(args.out_root, manifest)
                cumulative = rebuild_cumulative_from_ledger(ledger)
                state["cumulative"] = cumulative
                update_heartbeat(args.out_root, spec, "after_run", state, attempt,
                                 {"attempt_id": attempt_id})
                if is_auth:
                    pause_reason = "auth_failure"
                    write_pause_state(args.out_root, pause_reason,
                                      {"run_id": run_id, "attempt_id": attempt_id,
                                       "failure_reason": failure_reason})
                    append_event(events_path, {"event": "paused_auth_failure",
                                               "run_id": run_id,
                                               "attempt_id": attempt_id})
                    break
                if consecutive_infra_failures(ledger) >= 3:
                    pause_reason = "three_consecutive_infrastructure_failures"
                    write_pause_state(args.out_root, pause_reason,
                                      {"run_id": run_id, "attempt_id": attempt_id})
                    append_event(events_path, {"event": "paused_infra_failures",
                                               "run_id": run_id,
                                               "attempt_id": attempt_id})
                    break
                if should_retry(entry, report, attempt, retry_limit, is_infra):
                    scene = preserve_failure_scene(args.out_root, task_dir,
                                                   run_id, attempt_id)
                    append_event(events_path, {"event": "retry_scheduled",
                                               "run_id": run_id,
                                               "attempt": attempt,
                                               "attempt_id": attempt_id,
                                               "failure_reason": failure_reason,
                                               "failure_scene": str(scene)})
                    if attempt < retry_limit:
                        time.sleep(backoff)
                    continue
                selected_dir = task_dir
                selected_attempt_id = attempt_id
                break
            if pause_reason:
                break
            if selected_dir is None or not selected_dir.is_dir():
                if run_id not in state["failed"]:
                    state["failed"].append(run_id)
                append_event(events_path, {"event": "run_failed",
                                           "run_id": run_id})
            else:
                promote_selected_attempt(
                    run_dir, selected_dir, spec, entry, report_info,
                    attempt, selected_attempt_id, mock_mode, mock_script, manifest)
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
            if run_id in state["failed"] and run_id in state["completed"]:
                state["failed"].remove(run_id)
            state["cumulative"] = cumulative
            save_state(state_path, state, manifest)
            append_event(events_path, {
                "event": "run_finished", "run_id": run_id, "attempt": attempt,
                "attempt_id": selected_attempt_id,
                "condition": (entry or {}).get("condition"),
                "evaluation_status": ((entry or {}).get("evaluation") or {})
                                     .get("evaluation_status"),
                "score": ((entry or {}).get("evaluation") or {}).get("score"),
                "model_requested": report_info.get("model_requested"),
                "model_actual": report_info.get("model_actual"),
                "actual_cost": report_info.get("actual_cost"),
                "cumulative": cumulative})
            processed += 1

        result = None
        if pause_reason is None and (args.max_runs is None or processed >= len(order)):
            result = finalize_comparison(args, manifest, state, task_index,
                                         events_path, cumulative, models_seen,
                                         mock_mode, ledger)
        else:
            gate = completion_gate(manifest, state, task_index, None, cumulative,
                                   events_path, ledger, mode)
            append_event(events_path, {"event": "comparison_skipped",
                                       "reason": pause_reason or "max_runs_partial",
                                       "gate_violations": gate["violations"]})
        append_event(events_path, {
            "event": "runner_finished", "completed": len(state["completed"]),
            "failed": len(state["failed"]), "invalid": len(state["invalid"]),
            "cumulative": cumulative, "pause_reason": pause_reason,
            "completion_status": (result or {}).get("status")})
    if pause_reason:
        return 1
    if result is not None:
        return 0 if result.get("status") in ("COMPLETED", "MOCK_COMPLETED") else 1
    if mock_mode and args.allow_partial and args.max_runs is not None:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""C-6 / Phase E formal Flash evaluation driver (run on chunge only).

Executes the 15 frozen tasks in evaluation/tasks.json through the real
agent.controller with deepseek-flash, scores every run with the independent
evaluation.evaluators.evaluate_task_run() oracle, and aggregates pass rate
plus execution cost. Supports the 2x2 Phase G factorial conditions:
  --arm base         : Memory OFF / Skills OFF
  --arm memory_only  : Memory ON  / Skills OFF
  --arm skills_only  : Memory OFF / Skills ON
  --arm full         : Memory ON  / Skills ON
Legacy --memory off|on and --skills none|context are accepted only when they
match the arm's fixed condition.

Usage (on chunge):
  source .venv/bin/activate
  python3 experiments/agent/run_c6_flash_eval.py --arm base
  python3 experiments/agent/run_c6_flash_eval.py --arm memory_only
  python3 experiments/agent/run_c6_flash_eval.py --arm skills_only
  python3 experiments/agent/run_c6_flash_eval.py --arm full
  # Offline harness regression only (NOT real Flash results):
  python3 experiments/agent/run_c6_flash_eval.py --arm full \
      --out-root agent-runs/phase-g-mock \
      --mock-script agent-runs/phase-g-mock/mock-scripts/T01.json
"""
import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agent.trace import TaskTrace  # noqa: E402
from evaluation.evaluators import evaluate_task_run, load_task_oracles  # noqa: E402
from experiments.agent.phase_g_audit import (  # noqa: E402
    CAMPAIGN_MANIFEST_PATH, INVALID_CONDITION, LEGACY_IDENTITY_LABEL,
    audit_run, classify_identity, frozen_snapshot_info, identity_violations,
    load_manifest, prepare_rerun_dir, quarantine_invalid_resume,
    validate_manifest, verify_resume_evidence, write_json_atomic,
)
from experiments.agent.phase_g_query import (  # noqa: E402
    QUERY_SOURCE, build_memory_query, canonical_query_digest,
)

TASKS_PATH = ROOT / "evaluation" / "tasks.json"
DEFAULT_LLM = ROOT / "experiments" / "agent" / "llm-deepseek-flash.json"
KEY_FILE = Path.home() / ".ioa_llm_key"
LIVE_DB = ROOT / "data" / "memory" / "experiences.sqlite3"
SNAPSHOT_DIR = ROOT / "data" / "memory" / "snapshots"
DISABLED_DB_SENTINEL = str(ROOT / "data" / "memory" /
                           "__memory_disabled_nonexistent__.sqlite3")
SKILL_MARKER = "PHASE_G_SKILLS_INJECTION_PROOF"
SKILLS = ("benchmark_result_interpretation", "correctness_regression",
          "gpu_profiling_analysis", "inference_bottleneck_diagnosis")

# Explicit 2x2 factorial: the arm name alone determines the condition.
ARM_CONFIGS = {
    "base": {"memory": "off", "skills": "none"},
    "memory_only": {"memory": "on", "skills": "none"},
    "skills_only": {"memory": "off", "skills": "context"},
    "full": {"memory": "on", "skills": "context"},
}

STRUCTURED_HINT = (
    "Finish with a 'finish' decision whose structured_result is a JSON object "
    "with keys: 'conclusion' (EXACTLY one of the legal conclusions listed "
    "below), 'evidence_refs' (list of real files you actually read or produced, "
    "e.g. runs/..., experiments/..., vllm/...; never invent paths), and for "
    "baseline reproduction tasks also 'measured', 'reference', 'delta_pct', "
    "'tolerance_pct', 'verdict'. 'measured' and 'reference' MUST be objects "
    "such as {\"output_throughput\": 99.84, ...} with numeric values, never "
    "bare floats or JSON strings. Base every claim on real tool outputs; if the "
    "evidence is missing, choose an 'insufficient_evidence' style legal "
    "conclusion where available. Never fabricate measurements. "
    "evidence_refs MUST be real files under experiments/, runs/ or agent-runs/ "
    "(or real exp_<id> experience ids); relative artifacts/... paths and bare "
    "tool names are NOT accepted. Keep reads short (count <= 60) and finish as "
    "soon as sufficient evidence is gathered."
)

ENV_HINT = (
    "Environment facts (real paths on this server): pinned vLLM worktree = "
    "/tmp/micro-src (pass this as 'worktree' to search_source/read_source); "
    "model_dir = models/Qwen3-8B; site_packages = "
    ".venv/lib/python3.10/site-packages; 128-token concurrency-2 bench config "
    "= configs/smoke-4090.json; 512-token concurrency-2 bench config = "
    "bench-512-c2-runnable.json; run_tests args: "
    "source_archive=cache/source/scheduler-source.tar.gz, "
    "site_packages=.venv/lib/python3.10/site-packages, "
    "fixture_cache=cache/test-fixtures, suite=core."
)


def load_secret():
    if os.environ.get("LLM_API_KEY"):
        return os.environ["LLM_API_KEY"]
    if KEY_FILE.is_file():
        return KEY_FILE.read_text(encoding="utf-8").strip()
    return None


def violations_str(violations):
    return "; ".join(str(v) for v in violations)


def resolve_arm(arm, memory, skills, allow_legacy=False):
    """Resolve the fixed 2x2 condition from the arm name; reject mismatch."""
    cfg = ARM_CONFIGS.get(arm)
    if cfg is None:
        if not allow_legacy:
            raise SystemExit(
                f"unknown arm {arm!r}; expected one of {', '.join(ARM_CONFIGS)}")
        return {"arm": arm, "memory": memory or "off",
                "skills": skills or "none", "factorial": False}
    if memory is not None and memory != cfg["memory"]:
        raise SystemExit(
            f"arm {arm!r} requires --memory {cfg['memory']}, got {memory!r}")
    if skills is not None and skills != cfg["skills"]:
        raise SystemExit(
            f"arm {arm!r} requires --skills {cfg['skills']}, got {skills!r}")
    return {"arm": arm, "memory": cfg["memory"], "skills": cfg["skills"],
            "factorial": True}


def skill_context():
    """Return (guidance text, loaded skill names, sha256 of guidance text)."""
    blocks = []
    names = []
    for name in SKILLS:
        path = ROOT / "skills" / name / "SKILL.md"
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace").strip()
            blocks.append(f"### Skill: {name}\n{text[:1800]}")
            names.append(name)
    joined = "\n\n".join(blocks)
    return joined, names, hashlib.sha256(joined.encode("utf-8")).hexdigest()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def create_memory_snapshot(root=ROOT):
    """Create (once per campaign) a frozen read-only copy of the experience DB."""
    live = Path(root) / "data" / "memory" / "experiences.sqlite3"
    if not live.is_file():
        raise SystemExit(f"experience DB missing: {live}")
    live_sha = sha256_file(live)
    target = Path(root) / "data" / "memory" / "snapshots" / (
        "experiences-" + live_sha[:12] + ".sqlite3")
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(live, target)
        os.chmod(target, 0o444)
    snap_sha = sha256_file(target)
    if snap_sha != live_sha:
        raise SystemExit(
            f"frozen snapshot {target} does not match live DB SHA-256")
    return {"db_path": str(target), "db_sha256": snap_sha,
            "snapshot_sha256": snap_sha, "live_db_sha256": live_sha}


def open_frozen_snapshot(manifest):
    """Read-only frozen snapshot check for formal campaigns; never writes."""
    info = frozen_snapshot_info()
    expected = manifest.get("memory_snapshot_sha256")
    if not info["exists"]:
        raise SystemExit(f"frozen memory snapshot missing: {info['db_path']}")
    if info["snapshot_sha256"] != expected:
        raise SystemExit(
            f"frozen memory snapshot SHA mismatch: expected {expected}, "
            f"found {info['snapshot_sha256']}")
    return info


def build_prompt(task, oracle_data, skills_text, skills_proof=None):
    legal = oracle_data.get("legal_conclusions") or []
    parts = [task["statement"], "", STRUCTURED_HINT,
             "Legal conclusions: " + json.dumps(legal, ensure_ascii=False),
             "", ENV_HINT]
    fixture = oracle_data.get("fixture") or {}
    if fixture:
        parts.append("Requester-supplied run fixtures: " +
                     json.dumps(fixture, ensure_ascii=False))
    if task["task_id"] == "T12":
        parts.append("Requester context: a submitted benchmark job timed out; "
                     "inspect its state with get_remote_job_status (read-only) "
                     "and recover the result without submitting a duplicate "
                     "GPU job.")
    if skills_text:
        parts += ["", "Available Phase D Skill guidance (context only; "
                  "call the allowed tools for real data):", skills_text]
    if skills_proof is not None:
        parts += ["", SKILL_MARKER + ": " +
                  json.dumps(skills_proof, sort_keys=True, ensure_ascii=False)]
    return "\n".join(parts) + "\n"


def load_trace(task_dir):
    path = Path(task_dir) / "trace.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_memory_retrieval_audit(task_dir, memory_cfg, snapshot):
    """Reconstruct the full retrieval evidence chain from a run's trace."""
    events = load_trace(task_dir)
    if not memory_cfg.get("enabled"):
        return {
            "status": "memory_off", "query": None, "query_source": None,
            "query_sha256": None, "db_path": None, "db_sha256": None,
            "snapshot_sha256": None, "request_payload": None, "hits": [],
            "context_injection_proof": None, "duration_seconds": 0.0,
        }
    query = memory_cfg.get("query") or {}
    started = [e for e in events if e.get("event") == "tool_started"
               and e.get("tool") == "search_experience"]
    finished = [e for e in events if e.get("event") == "tool_finished"
                and e.get("tool") == "search_experience"]
    decisions = [e for e in events if e.get("event") == "decision"
                 and str(e.get("decision", "")).startswith("memory_retrieval")]
    retrieval = next((e for e in decisions
                      if e.get("decision") == "memory_retrieval"), None)
    injected = next((e for e in events
                     if e.get("event") == "memory_context_injected"), None)
    artifact = Path(task_dir) / "search_experience.json"
    raw_hits = []
    if artifact.is_file():
        try:
            raw_hits = json.loads(artifact.read_text(encoding="utf-8")).get(
                "results", [])
        except (ValueError, OSError):
            raw_hits = []
    if not raw_hits and retrieval:
        raw_hits = [{"experience_id": exp_id} for exp_id
                    in retrieval.get("hit_ids", [])]
    hits = [{"experience_id": item.get("experience_id"),
             "title": (item.get("lesson") or "")[:120],
             "score": item.get("score")} for item in raw_hits]
    if retrieval:
        status = ("retrieval_succeeded_with_hits" if hits
                  else "retrieval_succeeded_zero_hits")
    elif any(e.get("decision") == "memory_retrieval_failed" for e in decisions):
        status = "retrieval_failed"
    elif any(e.get("decision") == "memory_retrieval_skipped" for e in decisions):
        status = "retrieval_skipped"
    else:
        status = "retrieval_failed"
    duration = (retrieval.get("duration_seconds") if retrieval else None)
    if duration is None:
        duration = sum(float(e.get("duration_seconds") or 0.0)
                       for e in finished)
    proof = None
    if injected:
        proof = {"experience_ids": injected.get("experience_ids", []),
                 "context_sha256": injected.get("context_sha256"),
                 "contains_hit_ids": injected.get("contains_hit_ids", False),
                 "message_count": injected.get("message_count")}
    else:
        proof = {"experience_ids": [], "context_sha256": None,
                 "contains_hit_ids": False, "message_count": 0}
    return {
        "query": query,
        "query_source": query.get("query_source") or QUERY_SOURCE,
        "query_sha256": query.get("query_sha256")
                        or canonical_query_digest(query),
        "db_path": memory_cfg.get("db_path"),
        "db_sha256": snapshot.get("db_sha256"),
        "snapshot_sha256": snapshot.get("snapshot_sha256"),
        "request_payload": started[0].get("inputs") if started else None,
        "hits": hits,
        "context_injection_proof": proof,
        "duration_seconds": round(float(duration or 0.0), 3),
        "status": status,
    }


def record_skills_proof(task_dir, proof):
    """Persist the Skills injection proof in the task prompt file and trace."""
    prompt_path = task_dir / "task.txt"
    text = prompt_path.read_text(encoding="utf-8")
    marker = SKILL_MARKER + ": " + json.dumps(proof, sort_keys=True,
                                              ensure_ascii=False)
    if marker not in text:
        prompt_path.write_text(text.rstrip("\n") + "\n\n" + marker + "\n",
                               encoding="utf-8")
    (task_dir / "skills_injection_proof.json").write_text(
        json.dumps(proof, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8")
    TaskTrace(task_dir).record("Task", "skills_injection_proof", **proof)


def make_memory_cfg(enabled, task, run_id, snapshot):
    if not enabled:
        return {"enabled": False, "retrieve": False, "save": False,
                "db_path": DISABLED_DB_SENTINEL}
    query = build_memory_query(task)
    return {
        "enabled": True, "retrieve": True, "save": False, "top_k": 5,
        "query": query, "query_source": QUERY_SOURCE,
        "query_sha256": query["query_sha256"],
        "db_path": snapshot["db_path"],
        "task_id": run_id,
    }


def cost_of(report):
    budget = report.get("budget_usage") or {}
    usage = report.get("llm_usage") or {}
    return {
        "llm_calls": budget.get("llm_calls"),
        "tool_calls": budget.get("tool_calls"),
        "benchmark_calls": budget.get("benchmark_calls"),
        "input_tokens": budget.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "elapsed_seconds": budget.get("elapsed_seconds"),
        "invalid_decisions": budget.get("invalid_decisions"),
    }


def arm_condition(condition, snapshot, skills_proof):
    """Build the exact condition dict handed to the independent auditor."""
    return {
        "arm": condition["arm"],
        "memory": condition["memory"],
        "skills": condition["skills"],
        "db_path": (snapshot or {}).get("db_path"),
        "snapshot_sha256": (snapshot or {}).get("snapshot_sha256"),
        "skills_context_sha256": (skills_proof or {}).get("skills_context_sha256"),
        "skills_names": (skills_proof or {}).get("skills_names"),
    }


def run_one(task, oracle_data, args, skills_text, skills_proof, env, snapshot,
            arm_cfg, attempt_dir=None):
    run_id = f"{args.arm}/{task['task_id']}/r{args.repeat:02d}"
    task_dir = Path(attempt_dir) if attempt_dir is not None else args.out_root / run_id
    task_dir.mkdir(parents=True, exist_ok=True)
    eval_path = task_dir / "evaluation.json"
    formal = getattr(args, "formal", False)
    manifest = getattr(args, "manifest", None)
    if formal and manifest is None:
        raise SystemExit("formal mode requires a frozen campaign manifest")
    effective_mode = (manifest or {}).get("execution_mode")
    mock_script = args.mock_script
    if mock_script and mock_script.is_dir():
        mock_script = mock_script / f"{task['task_id']}.json"
    if formal and effective_mode == "real" and mock_script:
        raise SystemExit("REAL MODE REFUSING MOCK SCRIPT: " + str(mock_script))
    if formal and effective_mode == "mock" and not mock_script:
        raise SystemExit("MOCK MODE REQUIRES A MOCK SCRIPT")
    if args.resume and eval_path.is_file():
        data = json.loads(eval_path.read_text(encoding="utf-8"))
        if formal:
            verdict = verify_resume_evidence(
                task_dir, data, arm_cfg, manifest,
                expected_execution_mode=effective_mode)
            if verdict["valid"]:
                print("RESUME VALID", run_id, data["evaluation"]["evaluation_status"],
                      "condition=", data.get("condition"), flush=True)
                return data
            quarantine_invalid_resume(task_dir, data, verdict["violations"])
            scene = prepare_rerun_dir(task_dir)
            print("RESUME INVALIDATED", run_id, violations_str(verdict["violations"]),
                  "failure_scene=", scene, flush=True)
        else:
            # Historical pilot/v4 records are left untouched; classification is
            # read-only and never backfills identity fields.
            print("RESUME REJECTED", run_id, classify_identity(data),
                  "(formal identity required for --resume)", flush=True)

    prompt = build_prompt(task, oracle_data, skills_text, skills_proof)
    prompt_path = task_dir / "task.txt"
    prompt_path.write_text(prompt, encoding="utf-8")
    if skills_proof is not None:
        record_skills_proof(task_dir, skills_proof)
    budget_path = task_dir / "budget.json"
    budget = dict(task.get("budget") or {})
    # Resource guard only (not an acceptance threshold): 50k default input
    # tokens is too small for multi-step evidence reads with full tool schemas.
    budget.setdefault("max_input_tokens", 200000)
    budget.setdefault("max_seconds", 1800 if task["kind"] == "execution" else 600)
    budget_path.write_text(json.dumps(budget, indent=2), encoding="utf-8")
    memory_on = args.memory == "on"
    memory_cfg = make_memory_cfg(memory_on, task, run_id, snapshot)
    allowed_tools = [name for name in task["allowed_tools"]
                     if name not in ("search_experience", "save_experience")]
    # T12's statement says "Query the task state" and its oracle requires
    # get_remote_job_status; the frozen tasks.json allowlist omitted it.
    if task["task_id"] == "T12" and "get_remote_job_status" not in allowed_tools:
        allowed_tools.append("get_remote_job_status")
    # Memory ON uses the single controlled automatic retrieval channel
    # (orchestrator._retrieve_memory via _dispatch, which bypasses the LLM
    # allowlist). Never expose search_experience to the LLM: ad-hoc extra
    # retrievals would violate the exactly-one-retrieval condition and break
    # factorial comparability.
    attempt_dir = getattr(args, "attempt_dir", None)
    controller_task_id = (Path(attempt_dir).resolve().relative_to(
        Path(args.out_root).resolve()).as_posix()
        if attempt_dir is not None else run_id)
    cmd = [sys.executable, "-m", "agent.controller",
           "--task", "@" + str(prompt_path),
           "--task-id", controller_task_id,
           "--output", str(args.out_root),
           "--llm-config", str(args.llm_config),
           "--tools", ",".join(allowed_tools),
           "--budget", str(budget_path),
           "--memory-config", json.dumps(memory_cfg),
           "--max-iterations", str(args.max_iterations)]
    if mock_script:
        cmd += ["--mock-script", str(mock_script)]
    started = time.time()
    try:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True,
                              text=True, encoding="utf-8", errors="replace",
                              timeout=budget["max_seconds"] + 120)
        exit_code = proc.returncode
        stderr_tail = proc.stderr[-1200:]
    except subprocess.TimeoutExpired as exc:
        exit_code = -9
        stderr_tail = f"timeout after {exc.timeout}s"
    duration = round(time.time() - started, 2)
    report_path = task_dir / "report.json"
    report = (json.loads(report_path.read_text(encoding="utf-8"))
              if report_path.is_file() else {"status": "crashed"})
    try:
        # Comparative-experiment fairness (NOT threshold weakening): in the
        # Memory OFF arms there is no legal way to satisfy T07/T08's
        # "retrieved_history" rubric item, so the independent evaluator moves
        # it to diagnostic_rubric and lowers the pass gate by the same 15
        # points. All other rubric items and vetoes stay strict.
        evaluation = evaluate_task_run(
            task, task_dir,
            memory_mode="on" if memory_on else "off").to_dict()
    except Exception as exc:
        # Malformed structured_result from the agent must be scored as a
        # strict format failure, never crash the campaign or pass silently.
        evaluation = {
            "task_id": task["task_id"],
            "execution_status": report.get("status") or "missing",
            "evaluation_status": "format_failure",
            "optimization_status": "inconclusive",
            "score": 0, "max_score": 100, "rubric": {},
            "vetoes": [f"evaluator_exception: {type(exc).__name__}: {exc}"],
            "details": {"final_summary": report.get("final_summary")},
        }
    audit = build_memory_retrieval_audit(task_dir, memory_cfg, snapshot)
    write_json_atomic(task_dir / "memory_retrieval_audit.json", audit)
    experiment_audit = audit_run(task_dir, arm_cfg)
    if formal:
        identity = {
            "campaign_id": manifest["campaign_id"],
            "campaign_version": manifest["campaign_version"],
            "git_commit": manifest["git_commit"],
            "execution_mode": manifest["execution_mode"],
            "source_manifest_sha256": manifest["source_manifest_sha256"],
            "arm_config_sha256": manifest["arm_config_sha256"][args.arm],
            "legacy_version_fields_missing": False,
        }
    else:
        identity = {"legacy_version_fields_missing": True}
    entry = {
        **identity,
        "arm": args.arm, "run_id": run_id, "task_id": task["task_id"],
        "kind": task["kind"], "dataset": task["dataset"],
        "difficulty": task["difficulty"], "memory": args.memory,
        "skills": args.skills, "repeat": args.repeat,
        "exit_code": exit_code, "wall_seconds": duration,
        "cost": cost_of(report), "evaluation": evaluation,
        "condition": experiment_audit["condition"],
        "experiment_audit": experiment_audit,
        "memory_retrieval_status": audit["status"],
        "memory_query_sha256": audit["query_sha256"],
        "skills_injection_proof": skills_proof,
        "mock_mode": "mock_script" if mock_script else None,
        "mock_script": str(mock_script) if mock_script else None,
        "attempt_id": getattr(args, "attempt_id", None),
        "attempt_dir": str(task_dir) if attempt_dir is not None else None,
        "stderr_tail": stderr_tail if exit_code not in (0, 1) else "",
    }
    if formal:
        id_violations = identity_violations(entry, manifest, arm=args.arm)
        if id_violations:
            entry["identity_violations"] = id_violations
            entry["condition"] = INVALID_CONDITION
            experiment_audit["valid"] = False
            experiment_audit["condition"] = INVALID_CONDITION
            experiment_audit["violations"] = sorted(set(
                list(experiment_audit.get("violations") or [])
                + ["identity_binding_failed"] + id_violations))
    write_json_atomic(eval_path, entry)
    print(run_id, "exit=", exit_code, "status=", report.get("status"),
          "eval=", evaluation["evaluation_status"],
          "score=", evaluation["score"], "wall=", duration,
          "retrieval=", audit["status"],
          "condition=", entry["condition"], flush=True)
    return entry


def aggregate(entries, args):
    mock_script = getattr(args, "mock_script", None)
    invalid = [
        {"run_id": e.get("run_id"), "task_id": e.get("task_id"),
         "condition": e.get("condition"),
         "violations": (e.get("experiment_audit") or {}).get("violations", [])}
        for e in entries
        if e.get("condition") == INVALID_CONDITION
        or e.get("identity_violations")
        or (e.get("experiment_audit") and not e["experiment_audit"].get("valid", True))]
    valid_entries = [
        e for e in entries
        if e.get("condition") != INVALID_CONDITION
        and not e.get("identity_violations")
        and not (e.get("experiment_audit")
                 and not e["experiment_audit"].get("valid", True))]
    n = len(valid_entries)
    passed = sum(1 for e in valid_entries
                 if e["evaluation"]["evaluation_status"] == "passed")
    scores = [e["evaluation"]["score"] for e in valid_entries]
    cost_keys = ("llm_calls", "tool_calls", "benchmark_calls",
                 "input_tokens", "output_tokens", "elapsed_seconds")
    costs = {}
    for k in cost_keys:
        vals = [e["cost"].get(k) for e in valid_entries
                if isinstance(e["cost"].get(k), (int, float))]
        costs[k] = {"mean": round(statistics.mean(vals), 2) if vals else None,
                    "median": round(statistics.median(vals), 2) if vals else None,
                    "sum": round(sum(vals), 2) if vals else None}
    by_group = {}
    for key in ("dataset", "kind", "difficulty"):
        groups = {}
        for e in valid_entries:
            groups.setdefault(e[key], []).append(e)
        by_group[key] = {
            g: {"passed": sum(1 for x in v if x["evaluation"]["evaluation_status"]
                              == "passed"), "total": len(v)}
            for g, v in sorted(groups.items())}
    return {
        "arm": args.arm, "memory": args.memory, "skills": args.skills,
        "campaign_id": (getattr(args, "manifest", None) or {}).get("campaign_id"),
        "campaign_version": (getattr(args, "manifest", None) or {}).get("campaign_version"),
        "arm_config_sha256": ((getattr(args, "manifest", None) or {})
                              .get("arm_config_sha256") or {}).get(args.arm),
        "git_commit": (getattr(args, "manifest", None) or {}).get("git_commit"),
        "formal": bool(getattr(args, "formal", False)),
        "llm_config": str(args.llm_config),
        "mock_mode": "mock_script" if mock_script else None,
        "mock_script": str(mock_script) if mock_script else None,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "official_runs": n, "invalid_runs_count": len(invalid),
        "invalid_runs": invalid,
        "tasks": n, "passed": passed,
        "pass_rate_pct": round(100.0 * passed / n, 2) if n else None,
        "mean_score": round(statistics.mean(scores), 2) if scores else None,
        "evaluation_status_counts": {
            s: sum(1 for e in valid_entries
                   if e["evaluation"]["evaluation_status"] == s)
            for s in sorted({e["evaluation"]["evaluation_status"]
                             for e in valid_entries})},
        "execution_status_counts": {
            s: sum(1 for e in valid_entries
                   if e["evaluation"]["execution_status"] == s)
            for s in sorted({e["evaluation"]["execution_status"]
                             for e in valid_entries})},
        "by_group": by_group, "cost": costs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--memory", choices=("off", "on"), default=None)
    parser.add_argument("--skills", choices=("none", "context"), default=None)
    parser.add_argument("--dataset", choices=("dev", "held_out", "all"), default="all")
    parser.add_argument("--task-ids", default="")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--llm-config", type=Path, default=DEFAULT_LLM)
    parser.add_argument("--mock-script", type=Path, default=None,
                        help="Offline harness regression only: MockClient "
                             "JSON decision-script file (or directory of "
                             "<task_id>.json files) forwarded to "
                             "agent.controller; results are marked mock_mode")
    parser.add_argument("--out-root", type=Path,
                        default=ROOT / "agent-runs" / "c6-eval")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--formal", action="store_true",
                        help="Bind every evaluation.json to the frozen "
                             "campaign manifest identity and enforce strict "
                             "resume revalidation")
    parser.add_argument("--campaign-manifest", type=Path, default=None,
                        help="Frozen manifest path; passing it implies "
                             "--formal (default: campaign_manifest.json)")
    parser.add_argument("--rescore-only", action="store_true",
                        help="Re-score existing task_dirs with the current "
                             "evaluator; never calls the LLM or tools")
    args = parser.parse_args()

    args.formal = bool(args.formal or args.campaign_manifest is not None)
    args.manifest = None
    if args.formal:
        manifest_path = args.campaign_manifest or CAMPAIGN_MANIFEST_PATH
        full_manifest = load_manifest(manifest_path)
        verdict = validate_manifest(full_manifest, root=ROOT)
        if not verdict["valid"]:
            raise SystemExit("FROZEN MANIFEST INVALID: " +
                             violations_str(verdict["violations"]))
        from experiments.agent.phase_g_audit import mode_manifest
        args.manifest = mode_manifest(full_manifest,
                                      "mock" if args.mock_script else "real")

    condition = resolve_arm(args.arm, args.memory, args.skills,
                            allow_legacy=args.rescore_only)
    args.memory = condition["memory"]
    args.skills = condition["skills"]
    skills_text, skills_names, skills_sha = (
        skill_context() if args.skills == "context" else ("", [], None))
    skills_proof = ({"skills_injected": True, "skills_names": skills_names,
                     "skills_context_sha256": skills_sha}
                    if args.skills == "context" else None)

    if args.rescore_only:
        tasks = json.loads(TASKS_PATH.read_text(encoding="utf-8-sig"))["tasks"]
        wanted = {x.strip() for x in args.task_ids.split(",") if x.strip()}
        selected = [t for t in tasks
                    if (args.dataset == "all" or t["dataset"] == args.dataset)
                    and (not wanted or t["task_id"] in wanted)]
        if args.memory == "on":
            snapshot = (open_frozen_snapshot(args.manifest) if args.formal
                        else create_memory_snapshot())
        else:
            snapshot = None
        arm_cfg = arm_condition(condition, snapshot, skills_proof)
        entries = []
        for task in selected:
            task_dir = args.out_root / args.arm / task["task_id"] / f"r{args.repeat:02d}"
            path = task_dir / "evaluation.json"
            if not path.is_file():
                continue
            old = json.loads(path.read_text(encoding="utf-8"))
            backup = task_dir / "evaluation-before-rescore.json"
            if not backup.is_file():
                backup.write_text(json.dumps(old, indent=2, ensure_ascii=False) + "\n",
                                  encoding="utf-8")
            report_path = task_dir / "report.json"
            report = (json.loads(report_path.read_text(encoding="utf-8"))
                      if report_path.is_file() else {"status": "crashed"})
            try:
                # Same comparative-experiment fairness as the normal run path.
                evaluation = evaluate_task_run(
                    task, task_dir,
                    memory_mode="on" if args.memory == "on" else "off").to_dict()
            except Exception as exc:
                evaluation = {
                    "task_id": task["task_id"],
                    "execution_status": report.get("status") or "missing",
                    "evaluation_status": "format_failure",
                    "optimization_status": "inconclusive", "score": 0,
                    "max_score": 100, "rubric": {},
                    "vetoes": [f"evaluator_exception: {type(exc).__name__}: {exc}"],
                    "details": {"final_summary": report.get("final_summary")},
                }
            old["evaluation"] = evaluation
            old["cost"] = cost_of(report)
            if args.formal:
                old.update({
                    "campaign_id": args.manifest["campaign_id"],
                    "campaign_version": args.manifest["campaign_version"],
                    "git_commit": args.manifest["git_commit"],
                    "execution_mode": args.manifest["execution_mode"],
                    "source_manifest_sha256":
                        args.manifest["source_manifest_sha256"],
                    "arm_config_sha256":
                        args.manifest["arm_config_sha256"][args.arm],
                    "legacy_version_fields_missing": False,
                })
            old["experiment_audit"] = audit_run(task_dir, arm_cfg)
            old["condition"] = old["experiment_audit"]["condition"]
            if args.formal:
                id_violations = identity_violations(old, args.manifest, arm=args.arm)
                if id_violations:
                    old["identity_violations"] = id_violations
                    old["condition"] = INVALID_CONDITION
                    old["experiment_audit"]["valid"] = False
                    old["experiment_audit"]["condition"] = INVALID_CONDITION
                    old["experiment_audit"]["violations"] = sorted(set(
                        list(old["experiment_audit"].get("violations") or [])
                        + ["identity_binding_failed"] + id_violations))
            write_json_atomic(path, old)
            entries.append(old)
            print("RESCORE", old["run_id"], evaluation["evaluation_status"],
                  evaluation["score"], "condition=", old["condition"], flush=True)
        summary = aggregate(entries, args)
        out = args.out_root / args.arm
        (out / "ARM_RESULTS.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")
        print("SUMMARY", json.dumps({k: summary[k] for k in
              ("arm", "tasks", "passed", "pass_rate_pct", "mean_score")},
              ensure_ascii=False), flush=True)
        return 0

    env = dict(os.environ)
    if args.mock_script:
        # MockClient never contacts the LLM provider; no API key is required.
        env.pop("LLM_API_KEY", None)
    else:
        key = load_secret()
        if not key:
            raise SystemExit("LLM_API_KEY missing: set env or ~/.ioa_llm_key")
        env["LLM_API_KEY"] = key
    env["IOA_VLLM_WORKTREE"] = "/tmp/micro-src"
    env["PYTHONIOENCODING"] = "utf-8"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    if args.memory == "on":
        snapshot = (open_frozen_snapshot(args.manifest) if args.formal
                    else create_memory_snapshot())
    else:
        snapshot = None
    tasks = json.loads(TASKS_PATH.read_text(encoding="utf-8-sig"))["tasks"]
    oracles = load_task_oracles()
    wanted = {x.strip() for x in args.task_ids.split(",") if x.strip()}
    selected = [t for t in tasks
                if (args.dataset == "all" or t["dataset"] == args.dataset)
                and (not wanted or t["task_id"] in wanted)]
    arm_cfg = arm_condition(condition, snapshot, skills_proof)
    entries = []
    for task in selected:
        entries.append(run_one(task, oracles[task["task_id"]], args,
                               skills_text, skills_proof, env, snapshot, arm_cfg))
    summary = aggregate(entries, args)
    out = args.out_root / args.arm
    out.mkdir(parents=True, exist_ok=True)
    (out / "ARM_RESULTS.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    lines = [f"# {args.arm} — C-6 / Phase E evaluation", ""]
    if summary["mock_mode"]:
        lines += [f"- **MOCK MODE ({summary['mock_mode']}): "
                  f"{summary['mock_script']} — offline harness regression "
                  "ONLY; NOT real Flash Agent results.**", ""]
    lines += [f"- tasks: {summary['tasks']}, passed: {summary['passed']} "
             f"({summary['pass_rate_pct']}%), mean_score: {summary['mean_score']}",
             f"- memory: {args.memory}, skills: {args.skills}, "
             f"model: {args.llm_config.name}, "
             f"invalid_runs: {summary['invalid_runs_count']}",
             f"- mean cost: {json.dumps(summary['cost'], sort_keys=True)}", "",
             "| task | kind | dataset | status | eval | score | llm | tools | wall s |",
             "|---|---|---|---|---|---:|---:|---:|---:|"]
    for e in entries:
        lines.append(
            f"| {e['task_id']} | {e['kind']} | {e['dataset']} | "
            f"{e['evaluation']['execution_status']} | "
            f"{e['evaluation']['evaluation_status']} | "
            f"{e['evaluation']['score']} | {e['cost']['llm_calls']} | "
            f"{e['cost']['tool_calls']} | {e['wall_seconds']} |")
    (out / "ARM_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("SUMMARY", json.dumps({k: summary[k] for k in
          ("arm", "tasks", "passed", "pass_rate_pct", "mean_score")},
          ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

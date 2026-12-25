"""Independent condition auditor for the Phase G 2x2 factorial experiment.

A run is valid only if its trace and artifacts prove that its actual condition
matches the declared arm. Any violation returns condition="INVALID_EXPERIMENT"
with an exact violations list; the auditor never silently passes a run.
"""
import hashlib
import json
from pathlib import Path

from experiments.agent.phase_g_query import (  # noqa: E402
    QUERY_SOURCE, canonical_query_digest,
)

CONFIG_PATH = Path(__file__).resolve().with_name("phase_g_configs.json")
INVALID_CONDITION = "INVALID_EXPERIMENT"
MEMORY_TOOLS = ("search_experience", "save_experience")
SKILL_MARKER = "PHASE_G_SKILLS_INJECTION_PROOF"
SKILL_MARKERS = (SKILL_MARKER, "skills_context_sha256", "### Skill:")
DB_PATH_MARKERS = ("experiences.sqlite3", "data/memory/", "__memory_disabled_nonexistent__")


def load_config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def sha256_file(path):
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load_events(task_dir):
    path = Path(task_dir) / "trace.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _resolve(arm_config):
    global_cfg = load_config()
    if isinstance(arm_config, str):
        arm = arm_config
        cfg = dict(global_cfg["arms"].get(arm, {}))
        if not cfg:
            raise ValueError(f"unknown arm {arm!r}")
    elif isinstance(arm_config, dict):
        arm = arm_config.get("arm") or arm_config.get("name") or "custom"
        cfg = dict(global_cfg["arms"].get(arm, {}))
        cfg.update(arm_config)
    else:
        raise ValueError("arm_config must be an arm name or a mapping")
    return arm, cfg, global_cfg


def audit_run(task_dir, arm_config):
    """Audit one task directory against its declared factorial condition.

    Returns {valid, condition, violations, evidence}. `condition` is the arm
    name when valid, otherwise "INVALID_EXPERIMENT".
    """
    task_dir = Path(task_dir)
    arm, cfg, global_cfg = _resolve(arm_config)
    memory = cfg.get("memory", "off")
    skills = cfg.get("skills", "none")
    violations = []
    evidence = {"arm": arm, "memory": memory, "skills": skills,
                "task_dir": str(task_dir)}

    events = load_events(task_dir)
    trace_path = task_dir / "trace.jsonl"
    trace_text = trace_path.read_text(encoding="utf-8") if trace_path.is_file() else ""
    prompt_path = task_dir / "task.txt"
    prompt_text = prompt_path.read_text(encoding="utf-8") if prompt_path.is_file() else ""
    audit = _read_json(task_dir / "memory_retrieval_audit.json")
    skills_proof_file = _read_json(task_dir / "skills_injection_proof.json")
    evidence["trace_events"] = len(events)

    tool_events = [e for e in events
                   if e.get("event") in ("tool_started", "tool_finished")
                   and e.get("tool") in MEMORY_TOOLS]
    memory_decisions = [e for e in events
                        if e.get("event") == "decision"
                        and str(e.get("decision", "")).startswith("memory_")]
    injection_events = [e for e in events
                        if e.get("event") == "memory_context_injected"]
    skills_events = [e for e in events
                     if e.get("event") == "skills_injection_proof"]

    if memory == "off":
        if tool_events:
            violations.append(
                "memory_off_forbidden_tool_events: " +
                ", ".join(f"{e.get('event')}/{e.get('tool')}" for e in tool_events))
        forbidden_decisions = [e.get("decision") for e in memory_decisions
                               if str(e.get("decision", "")).startswith(
                                   ("memory_retrieval", "memory_save"))]
        if forbidden_decisions:
            violations.append(
                "memory_off_forbidden_decisions: " +
                ", ".join(str(d) for d in forbidden_decisions))
        if injection_events:
            violations.append("memory_off_forbidden_memory_context_injected")
        for marker in DB_PATH_MARKERS:
            if marker in trace_text:
                violations.append("memory_off_experience_db_path_in_trace: " + marker)
        db_keys = [e for e in events
                   if any(key == "db_path" for key in e)]
        if db_keys:
            violations.append("memory_off_db_path_in_trace_event")
        if audit is None or audit.get("status") != "memory_off":
            violations.append("memory_off_retrieval_audit_status_not_memory_off")
        evidence["retrieval_status"] = (audit or {}).get("status")
    elif memory == "on":
        if audit is None:
            violations.append("memory_on_missing_retrieval_audit")
            audit = {}
        status = audit.get("status")
        evidence["retrieval_status"] = status
        query = audit.get("query") or {}
        query_sha = audit.get("query_sha256")
        if query.get("query_source") != QUERY_SOURCE:
            violations.append("memory_on_invalid_query_source")
        if not isinstance(query_sha, str) or query_sha != canonical_query_digest(query):
            violations.append("memory_on_query_sha256_mismatch")
        if status not in ("retrieval_succeeded_with_hits",
                          "retrieval_succeeded_zero_hits"):
            violations.append(f"memory_on_invalid_retrieval_status: {status}")
        retrieval = [e for e in events if e.get("event") == "decision"
                     and e.get("decision") == "memory_retrieval"]
        skipped = [e for e in events if e.get("event") == "decision"
                   and e.get("decision") == "memory_retrieval_skipped"]
        failed = [e for e in events if e.get("event") == "decision"
                  and e.get("decision") == "memory_retrieval_failed"]
        if skipped:
            violations.append("memory_on_memory_retrieval_skipped")
        if failed:
            violations.append("memory_on_memory_retrieval_failed")
        if len(retrieval) != 1:
            violations.append(
                f"memory_on_expected_exactly_one_memory_retrieval_got_{len(retrieval)}")
        started = [e for e in events if e.get("event") == "tool_started"
                   and e.get("tool") == "search_experience"]
        finished = [e for e in events if e.get("event") == "tool_finished"
                    and e.get("tool") == "search_experience"
                    and e.get("status") == "succeeded"]
        if len(started) != 1 or len(finished) != 1:
            violations.append(
                f"memory_on_expected_one_real_search_experience_got_"
                f"{len(started)}_started_{len(finished)}_succeeded")
        expected_snapshot_path = cfg.get("db_path")
        expected_snapshot_sha = (cfg.get("snapshot_sha256") or cfg.get("db_sha256")
                                 or global_cfg["snapshot_policy"]["snapshot_sha256"])
        if expected_snapshot_path and started:
            actual_path = (started[0].get("inputs") or {}).get("db_path")
            if actual_path != expected_snapshot_path:
                violations.append("memory_on_db_path_mismatch_with_frozen_snapshot")
        if audit.get("db_path") != expected_snapshot_path and expected_snapshot_path:
            violations.append("memory_on_audit_db_path_mismatch")
        if audit.get("db_sha256") != expected_snapshot_sha:
            violations.append("memory_on_db_sha256_mismatch_with_frozen_snapshot")
        if audit.get("snapshot_sha256") != expected_snapshot_sha:
            violations.append("memory_on_snapshot_sha256_mismatch")
        on_disk_sha = sha256_file(expected_snapshot_path or "")
        if on_disk_sha and on_disk_sha != expected_snapshot_sha:
            violations.append("memory_on_frozen_snapshot_file_hash_changed")
        if retrieval:
            rec = retrieval[0]
            if rec.get("query_sha256") != query_sha:
                violations.append("memory_on_decision_query_sha256_mismatch")
            if rec.get("status") != status:
                violations.append("memory_on_decision_status_mismatch")
            if status == "retrieval_succeeded_with_hits" and not rec.get("hit_ids"):
                violations.append("memory_on_zero_hits_with_hits_status")
        if started and audit.get("request_payload") != started[0].get("inputs"):
            violations.append("memory_on_request_payload_mismatch")
        hits = audit.get("hits") or []
        evidence["hits"] = [h.get("experience_id") for h in hits]
        proof = audit.get("context_injection_proof") or {}
        evidence["context_injection_proof"] = proof
        if hits:
            hit_ids = {h.get("experience_id") for h in hits if h.get("experience_id")}
            if not proof.get("contains_hit_ids"):
                violations.append("memory_on_context_injection_proof_not_contains_hit_ids")
            if not hit_ids.issubset(set(proof.get("experience_ids") or [])):
                violations.append("memory_on_context_injection_proof_missing_hit_ids")
            if len(injection_events) != 1:
                violations.append(
                    f"memory_on_expected_one_memory_context_injected_got_{len(injection_events)}")
            elif injection_events[0].get("context_sha256") != proof.get("context_sha256"):
                violations.append("memory_on_context_sha256_mismatch")
            elif not injection_events[0].get("contains_hit_ids"):
                violations.append("memory_on_trace_context_contains_hit_ids_false")
        duration = audit.get("duration_seconds")
        if not isinstance(duration, (int, float)) or duration < 0:
            violations.append("memory_on_invalid_duration_seconds")
        if not isinstance(audit.get("request_payload"), dict):
            violations.append("memory_on_missing_request_payload")
    else:
        violations.append(f"unknown_memory_condition: {memory}")

    if skills == "none":
        for label, text in (("prompt", prompt_text), ("trace", trace_text)):
            for marker in SKILL_MARKERS:
                if marker in text:
                    violations.append(f"skills_off_marker_in_{label}: {marker}")
        if skills_events or skills_proof_file is not None:
            violations.append("skills_off_forbidden_skills_injection_proof")
    elif skills == "context":
        expected_sha = (cfg.get("skills_context_sha256")
                        or global_cfg["skills_policy"]["skills_context_sha256"])
        expected_names = (cfg.get("skills_names")
                          or global_cfg["skills_policy"]["skills_names"])
        evidence["expected_skills_context_sha256"] = expected_sha
        if len(skills_events) != 1:
            violations.append(
                f"skills_on_expected_one_skills_injection_proof_got_{len(skills_events)}")
        else:
            proof = skills_events[0]
            evidence["skills_proof"] = proof
            if proof.get("skills_context_sha256") != expected_sha:
                violations.append("skills_on_skills_context_sha256_mismatch")
            if proof.get("skills_names") != expected_names:
                violations.append("skills_on_skills_names_mismatch")
            if not proof.get("skills_injected"):
                violations.append("skills_on_skills_injected_flag_false")
        if SKILL_MARKER not in prompt_text or expected_sha not in prompt_text:
            violations.append("skills_on_missing_injection_proof_in_prompt")
        for name in expected_names:
            if name not in prompt_text:
                violations.append(f"skills_on_missing_skill_in_prompt: {name}")
        if (skills_proof_file or {}).get("skills_context_sha256") != expected_sha:
            violations.append("skills_on_skills_injection_proof_file_mismatch")
    else:
        violations.append(f"unknown_skills_condition: {skills}")

    valid = not violations
    return {
        "valid": valid,
        "condition": arm if valid else INVALID_CONDITION,
        "violations": violations,
        "evidence": evidence,
    }

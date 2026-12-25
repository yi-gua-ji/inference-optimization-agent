"""Independent condition auditor for the Phase G 2x2 factorial experiment.

A run is valid only if its trace and artifacts prove that its actual condition
matches the declared arm. Any violation returns condition="INVALID_EXPERIMENT"
with an exact violations list; the auditor never silently passes a run.
"""
import hashlib
import json
import os
import re
from pathlib import Path

from experiments.agent.phase_g_query import (  # noqa: E402
    QUERY_SOURCE, canonical_query_digest,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(__file__).resolve().with_name("phase_g_configs.json")
CAMPAIGN_MANIFEST_PATH = Path(__file__).resolve().with_name("campaign_manifest.json")
SOURCE_MANIFEST_PATH = Path(__file__).resolve().with_name("source_manifest.json")
SOURCE_MANIFEST_VERSION = "g02-source-v1"
# Development provenance only (HEAD of local git at freeze). chunge has no
# .git directory; execution identity is proven by source_manifest_sha256.
GIT_COMMIT_AT_FREEZE = "e3c51cc6efa5a1fa1f8bddf6279b5cbe7206d47b"
EXECUTION_MODES = ("mock", "real")
MODE_IDENTITY_DEFAULTS = {
    "mock": {
        "campaign_id": "phase-g02-mock",
        "campaign_version": "g02-frozen-20261225-v2-mock",
        "execution_mode": "mock",
        "out_root": "agent-runs/g02-mock",
        "permitted_out_roots": ("agent-runs/g02-mock",
                                "agent-runs/g02-mock-016"),
    },
    "real": {
        "campaign_id": "phase-g02-real",
        "campaign_version": "g02-frozen-20261225-v2-real",
        "execution_mode": "real",
        "out_root": "agent-runs/g02-real",
        "permitted_out_roots": ("agent-runs/g02-real",),
    },
}
EXPECTED_ARMS = ("base", "memory_only", "skills_only", "full")
LEGACY_IDENTITY_LABEL = "legacy version fields missing"
IDENTITY_FIELDS = ("campaign_id", "campaign_version", "git_commit",
                   "execution_mode", "source_manifest_sha256",
                   "arm_config_sha256", "condition", "experiment_audit",
                   "legacy_version_fields_missing")
MOCK_MODE_MARKERS = ("mock-model", "DRY_RUN_MOCK_NOT_REAL_API_RESULTS",
                     "mock_script", "mock_script_directory")
SOURCE_ROOTS = ("agent", "evaluation", "experiments/agent", "skills",
                "microbench", "analysis", "campaigns/formal-v1")
SOURCE_CONFIG_FILES = (
    "smoke.json", "smoke-4090.json", "bench-512-c2.json",
    "evaluation/tasks.json", "evaluation/oracles/tasks.json",
    "evaluation/ground_truth.json", "evaluation/acceptance_policy_v2.json",
    "experiments/agent/phase_g_configs.json",
    "experiments/agent/llm-deepseek-flash.json",
    "experiments/agent/llm-deepseek-pro.json",
)
EXCLUDED_SOURCE_DIRS = frozenset((
    "agent-runs", "runs", "acceptance-runs", "archives", "data", "cache",
    "__pycache__", ".venv", ".pytest_cache", "weekend-runs",
    "experiments/microbenchmark", "experiments/phase-f",
    "experiments/profiling-v2", "experiments/correctness",
))
EXCLUDED_SOURCE_FILES = frozenset((
    "experiments/agent/campaign_manifest.json",
    "experiments/agent/source_manifest.json",
))
EVALUATOR_FILES = ("evaluation/evaluator.py", "evaluation/evaluators.py")
SKILL_NAMES = ("benchmark_result_interpretation", "correctness_regression",
               "gpu_profiling_analysis", "inference_bottleneck_diagnosis")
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


def _source_relpaths(root=ROOT):
    """Deterministic enumeration of every execution-relevant source file.

    Covers Python sources, Skills, schema/config JSON, tasks, oracle and
    evaluator configs. Excludes experiment outputs, caches, secrets and both
    manifests (to avoid a circular self-hash).
    """
    root = Path(root)
    rels = set()
    for path in sorted(root.glob("*.py")):
        rel = path.name
        if "key" not in rel.lower() and rel not in EXCLUDED_SOURCE_FILES:
            rels.add(rel)
    for rel in SOURCE_CONFIG_FILES:
        if (root / rel).is_file() and "key" not in rel.lower():
            rels.add(rel)
    for src_root in SOURCE_ROOTS:
        base = root / src_root
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            parts = set(Path(rel).parts)
            if parts & EXCLUDED_SOURCE_DIRS:
                continue
            if rel in EXCLUDED_SOURCE_FILES or "key" in path.name.lower():
                continue
            if (path.suffix == ".py" or path.name == "SKILL.md"
                    or path.name == "schema.json"
                    or (path.suffix == ".json" and src_root == "evaluation")):
                rels.add(rel)
    return sorted(rels)


def build_source_manifest(root=ROOT):
    """Compute the canonical content hash of all frozen execution sources."""
    root = Path(root)
    files = {rel: sha256_file(root / rel) for rel in _source_relpaths(root)}
    payload = {
        "version": SOURCE_MANIFEST_VERSION,
        "file_count": len(files),
        "files": files,
    }
    digest = canonical_json_sha256(payload)
    return {**payload, "source_manifest_sha256": digest}


def write_source_manifest(root=ROOT, path=SOURCE_MANIFEST_PATH):
    """Freeze source_manifest.json on disk from the current live sources."""
    manifest = build_source_manifest(root)
    write_json_atomic(path, manifest)
    return manifest


def load_source_manifest(path=SOURCE_MANIFEST_PATH):
    return _read_json(path)


def mode_manifest(manifest, mode):
    """Return the frozen effective manifest for one execution mode."""
    if mode not in EXECUTION_MODES:
        raise ValueError(f"unknown execution mode {mode!r}")
    effective = dict(manifest)
    block = (manifest.get("mode_identities") or {}).get(mode)
    if block is None:
        return effective
    effective.update({k: v for k, v in block.items()
                      if k not in ("arm_config_sha256", "permitted_out_roots")})
    effective["arm_config_sha256"] = dict(block.get("arm_config_sha256") or {})
    effective["permitted_out_roots"] = tuple(block.get("permitted_out_roots") or ())
    return effective


def _mock_artifacts_in(obj, path=""):
    """Find forbidden Mock markers inside a dict/list/string payload.

    Null-valued keys such as ``"mock_script": null`` are normal in Real mode
    and are never treated as contamination.
    """
    hits = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            where = f"{path}.{key}" if path else str(key)
            if key in ("mock_mode", "mock_script") and value is not None:
                hits.append(f"{where}={value!r}")
            if key == "execution_mode" and value not in (None, "real"):
                hits.append(f"{where}={value!r}")
            hits.extend(_mock_artifacts_in(value, where))
    elif isinstance(obj, list):
        for idx, value in enumerate(obj):
            hits.extend(_mock_artifacts_in(value, f"{path}[{idx}]"))
    elif isinstance(obj, str):
        for marker in MOCK_MODE_MARKERS:
            if marker in obj:
                hits.append(f"{path}:{marker}")
    return hits


def assert_no_mock_contamination(out_root, mode, manifest):
    """Hard guard: Real mode never inherits any Mock evidence or artifacts."""
    out_root = Path(out_root)
    if mode != "real":
        return []
    hits = []
    candidates = [out_root / name for name in
                  ("state.json", "G02_RESULTS.json", "pause_state.json",
                   "attempt_ledger.json")]
    candidates += [out_root / "events.jsonl"]
    candidates += list(out_root.glob("*/*/r*/evaluation.json"))
    candidates += list(out_root.glob("*/*/r*/repeat_summary.json"))
    candidates += list(out_root.glob("*/*/r*/report.json"))
    for path in dict.fromkeys(candidates):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for marker in ("mock-model", "DRY_RUN_MOCK_NOT_REAL_API_RESULTS"):
            if marker in text:
                hits.append(f"{path.relative_to(out_root)}:{marker}")
        if path.suffix == ".jsonl":
            objects = []
            for line in text.splitlines():
                if line.strip():
                    try:
                        objects.append(json.loads(line))
                    except ValueError:
                        pass
        else:
            try:
                objects = [json.loads(text)]
            except ValueError:
                objects = []
        for obj in objects:
            if isinstance(obj, dict):
                for hit in _mock_artifacts_in(obj):
                    hits.append(f"{path.relative_to(out_root)}:{hit}")
                if obj.get("campaign_id") not in (None,
                                                  manifest["campaign_id"]):
                    hits.append(f"{path.relative_to(out_root)}:campaign_id="
                                f"{obj.get('campaign_id')!r}")
    if hits:
        raise SystemExit("REAL MODE MOCK CONTAMINATION REFUSED: " +
                         "; ".join(sorted(set(hits))[:20]))
    return hits


def check_state_identity(state, manifest):
    """Refuse to overwrite state.json whose frozen identity differs."""
    violations = []
    for key in ("execution_mode", "campaign_id", "campaign_version",
                "source_manifest_sha256"):
        expected = manifest.get(key)
        actual = state.get(key)
        if expected is None:
            violations.append(f"state_identity_manifest_missing_{key}")
        elif actual != expected:
            violations.append(f"state_identity_{key}_mismatch")
    if manifest.get("execution_mode") == "real" and state.get("mock_mode") is not None:
        violations.append("state_identity_real_with_mock_mode")
    if violations:
        raise SystemExit("STATE IDENTITY MISMATCH — REFUSING TO OVERWRITE: " +
                         ", ".join(violations))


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


# ---------------------------------------------------------------------------
# Frozen campaign identity binding (G-01.5 Commit 1)
# ---------------------------------------------------------------------------

def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json_sha256(payload):
    return sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                   ensure_ascii=False))


def _field(entry, name, default=None):
    if entry.get(name) is not None:
        return entry[name]
    for key in ("evaluation", "metadata", "config"):
        nested = entry.get(key)
        if isinstance(nested, dict) and nested.get(name) is not None:
            return nested[name]
    return default


def skills_context_sha256(root=ROOT):
    """Read-only SHA-256 of the exact skills context injected into prompts."""
    blocks = []
    for name in SKILL_NAMES:
        path = Path(root) / "skills" / name / "SKILL.md"
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace").strip()
            blocks.append(f"### Skill: {name}\n{text[:1800]}")
    return sha256_text("\n\n".join(blocks))


def frozen_snapshot_info(root=ROOT):
    """Resolve the frozen read-only memory snapshot without writing anything."""
    cfg = load_config() if Path(root) == ROOT else json.loads(
        (Path(root) / "experiments" / "agent" / "phase_g_configs.json")
        .read_text(encoding="utf-8"))
    policy = cfg["snapshot_policy"]
    snapshot_path = Path(root) / policy["snapshot_dir"] / policy["snapshot_filename"]
    live_path = Path(root) / policy["source_db"]
    snap_sha = sha256_file(snapshot_path)
    return {
        "db_path": str(snapshot_path),
        "db_sha256": snap_sha,
        "snapshot_sha256": snap_sha,
        "live_db_sha256": sha256_file(live_path),
        "exists": snap_sha is not None,
    }


def expected_file_digests(root=ROOT):
    root = Path(root)
    evaluator = {}
    for rel in EVALUATOR_FILES:
        evaluator[rel] = sha256_file(root / rel)
    return {
        "task_set_sha256": sha256_file(root / "evaluation" / "tasks.json"),
        "oracle_sha256": sha256_file(root / "evaluation" / "oracles" / "tasks.json"),
        "evaluator_sha256": evaluator,
        "model_config_sha256": sha256_file(
            root / "experiments" / "agent" / "llm-deepseek-flash.json"),
        "memory_snapshot_sha256": frozen_snapshot_info(root)["snapshot_sha256"],
        "skills_context_sha256": skills_context_sha256(root),
        "phase_g_config_sha256": sha256_file(
            root / "experiments" / "agent" / "phase_g_configs.json"),
        "source_manifest_sha256": build_source_manifest(root)[
            "source_manifest_sha256"],
    }


def compute_arm_config_sha256(arm, identity, config=None):
    """Bind one arm to campaign version + all frozen source/snapshot digests."""
    config = config or load_config()
    arm_cfg = config["arms"][arm]
    payload = {
        "arm": arm,
        "arm_config": arm_cfg,
        "campaign_id": identity.get("campaign_id"),
        "campaign_version": identity.get("campaign_version"),
        "execution_mode": identity.get("execution_mode"),
        "source_manifest_sha256": identity.get("source_manifest_sha256"),
        "task_set_sha256": identity.get("task_set_sha256"),
        "oracle_sha256": identity.get("oracle_sha256"),
        "evaluator_sha256": identity.get("evaluator_sha256"),
        "model_config_sha256": identity.get("model_config_sha256"),
        "memory_snapshot_sha256": identity.get("memory_snapshot_sha256"),
        "skills_context_sha256": identity.get("skills_context_sha256"),
        "phase_g_config_sha256": identity.get("phase_g_config_sha256"),
    }
    return canonical_json_sha256(payload)


def git_head_commit(root=ROOT):
    """Read local git HEAD without invoking git; None when no .git exists."""
    git_dir = Path(root) / ".git"
    head = git_dir / "HEAD"
    if not head.is_file():
        return None
    text = head.read_text(encoding="utf-8").strip()
    if re.fullmatch(r"[0-9a-f]{40}", text):
        return text
    match = re.fullmatch(r"ref:\s*(\S+)", text)
    if not match:
        return None
    ref = git_dir / match.group(1)
    if ref.is_file():
        value = ref.read_text(encoding="utf-8").strip()
        return value if re.fullmatch(r"[0-9a-f]{40}", value) else None
    packed = git_dir / "packed-refs"
    if packed.is_file():
        for line in packed.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == match.group(1):
                return parts[0] if re.fullmatch(r"[0-9a-f]{40}", parts[0]) else None
    return None


def load_manifest(path=CAMPAIGN_MANIFEST_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def validate_manifest(manifest=None, path=CAMPAIGN_MANIFEST_PATH, root=ROOT):
    """Validate frozen manifest against live files (read-only).

    Git HEAD is development provenance only: on chunge ``git_head_commit()``
    returns None and validation still succeeds because the canonical
    ``source_manifest_sha256`` proves the exact live execution version.
    """
    manifest = manifest if manifest is not None else load_manifest(path)
    root = Path(root)
    expected = expected_file_digests(root)
    live_source = build_source_manifest(root)
    violations = []
    required = ("campaign_id", "campaign_version", "git_commit",
                "execution_mode", "source_manifest_sha256", "mode_identities",
                "out_root", "random_seed", "repeats", "task_order",
                "budget_config", "runtime_env")
    for key in required:
        if key not in manifest:
            violations.append(f"manifest_missing_{key}")
    commit = manifest.get("git_commit")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        violations.append("git_commit_not_sha1")
    elif commit != GIT_COMMIT_AT_FREEZE:
        violations.append("git_commit_mismatch_with_frozen_head")
    head = git_head_commit(root)
    # Provenance only: head != commit is reported, never a validation bypass.
    for key, value in expected.items():
        declared = manifest.get(key)
        if declared != value:
            violations.append(f"{key}_mismatch")
    declared_source_sha = manifest.get("source_manifest_sha256")
    if declared_source_sha != live_source["source_manifest_sha256"]:
        violations.append("source_manifest_sha256_mismatch")
    missing_sources = [rel for rel, sha in live_source["files"].items()
                       if sha is None]
    on_disk_source = load_source_manifest(
        root / "experiments/agent/source_manifest.json"
        if root != ROOT else SOURCE_MANIFEST_PATH)
    missing_sources.extend(sorted(set((on_disk_source or {}).get("files") or {})
                                  - set(live_source["files"])))
    if missing_sources:
        violations.append("source_manifest_missing_files: " +
                          ", ".join(sorted(set(missing_sources))[:10]))
    if on_disk_source != live_source:
        violations.append("source_manifest_file_drift")
    mode = manifest.get("execution_mode")
    if mode not in EXECUTION_MODES:
        violations.append("execution_mode_invalid")
    mode_blocks = manifest.get("mode_identities") or {}
    if set(mode_blocks) != set(EXECUTION_MODES):
        violations.append("mode_identities_missing_mode")
    roots_seen = set()
    for mode_name, defaults in MODE_IDENTITY_DEFAULTS.items():
        block = mode_blocks.get(mode_name) or {}
        for key, expected_value in (("campaign_id", defaults["campaign_id"]),
                                    ("execution_mode", mode_name),
                                    ("out_root", defaults["out_root"]),
                                    ("source_manifest_sha256", declared_source_sha)):
            if block.get(key) != expected_value:
                violations.append(f"mode_identities_{mode_name}_{key}_mismatch")
        roots_seen.add(block.get("out_root"))
        identity = dict(expected, campaign_id=defaults["campaign_id"],
                        campaign_version=block.get("campaign_version"),
                        execution_mode=mode_name,
                        source_manifest_sha256=declared_source_sha)
        frozen_arm_shas = {}
        for arm in EXPECTED_ARMS:
            frozen_arm_shas[arm] = compute_arm_config_sha256(arm, identity)
            declared = (block.get("arm_config_sha256") or {}).get(arm)
            if declared != frozen_arm_shas[arm]:
                violations.append(
                    f"mode_identities_{mode_name}_arm_config_sha256_mismatch:{arm}")
        if mode_name == mode:
            for arm in EXPECTED_ARMS:
                if (manifest.get("arm_config_sha256") or {}).get(arm) != frozen_arm_shas[arm]:
                    violations.append(f"arm_config_sha256_mismatch:{arm}")
    if len(roots_seen) != len(EXECUTION_MODES):
        violations.append("mode_identities_out_root_not_distinct")
    if manifest.get("out_root") != MODE_IDENTITY_DEFAULTS.get(mode, {}).get("out_root"):
        violations.append("out_root_mismatch_with_mode_identity")
    if manifest.get("campaign_id") != MODE_IDENTITY_DEFAULTS.get(mode, {}).get("campaign_id"):
        violations.append("campaign_id_mismatch_with_mode_identity")
    if manifest.get("campaign_version") != MODE_IDENTITY_DEFAULTS.get(
            mode, {}).get("campaign_version"):
        violations.append("campaign_version_mismatch_with_mode_identity")
    frozen_arm_shas = {}
    for arm in EXPECTED_ARMS:
        identity = dict(expected, campaign_id=manifest.get("campaign_id"),
                        campaign_version=manifest.get("campaign_version"),
                        execution_mode=mode,
                        source_manifest_sha256=declared_source_sha)
        frozen_arm_shas[arm] = compute_arm_config_sha256(arm, identity)
        declared = (manifest.get("arm_config_sha256") or {}).get(arm)
        if declared != frozen_arm_shas[arm]:
            violations.append(f"arm_config_sha256_mismatch:{arm}")
    if manifest.get("repeats") != 3:
        violations.append("repeats_not_3")
    if not isinstance(manifest.get("task_order"), list) or len(manifest["task_order"]) != 180:
        violations.append("task_order_not_180_entries")
    runtime = manifest.get("runtime_env") or {}
    for key in ("python", "vllm", "host", "gpu", "flock"):
        if not runtime.get(key):
            violations.append(f"runtime_env_missing_{key}")
    budget_cfg = manifest.get("budget_config") or {}
    if budget_cfg.get("price_table") is None and budget_cfg.get("max_total_actual_cost") is not None:
        violations.append("actual_cost_without_price_table")
    return {
        "valid": not violations,
        "violations": violations,
        "expected": expected,
        "expected_arm_config_sha256": frozen_arm_shas,
        "source_manifest_sha256": live_source["source_manifest_sha256"],
        "source_manifest": live_source,
        "git_head": head,
        "manifest": manifest,
    }


def classify_identity(entry_or_path):
    """Read-only classification of an evaluation record's version identity.

    Returns LEGACY_IDENTITY_LABEL for historical pilot/v4 records that lack
    frozen identity fields; never edits or backfills raw files.
    """
    if isinstance(entry_or_path, dict):
        entry = entry_or_path
    else:
        path = Path(entry_or_path)
        if path.is_dir():
            path = path / "evaluation.json"
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return LEGACY_IDENTITY_LABEL
    if not isinstance(entry, dict):
        return LEGACY_IDENTITY_LABEL
    if entry.get("legacy_version_fields_missing") is True:
        return LEGACY_IDENTITY_LABEL
    if (_field(entry, "campaign_version") is None
            or _field(entry, "arm_config_sha256") is None):
        return LEGACY_IDENTITY_LABEL
    return "formal"


def identity_violations(entry, manifest, arm=None):
    """Return all identity violations for a formal evaluation record."""
    arm = arm or entry.get("arm")
    violations = []
    expected_mode = manifest.get("execution_mode")
    declared_mode = _field(entry, "execution_mode")
    if expected_mode is not None:
        if declared_mode is None:
            violations.append("identity_execution_mode_missing")
        elif declared_mode != expected_mode:
            violations.append("identity_execution_mode_mismatch")
    expected_source_sha = manifest.get("source_manifest_sha256")
    declared_source_sha = _field(entry, "source_manifest_sha256")
    if expected_source_sha is not None:
        if declared_source_sha is None:
            violations.append("identity_source_manifest_sha256_missing")
        elif declared_source_sha != expected_source_sha:
            violations.append("identity_source_manifest_sha256_mismatch")
    version = _field(entry, "campaign_version")
    if version is None:
        violations.append("identity_campaign_version_missing")
    elif version != manifest.get("campaign_version"):
        violations.append("identity_campaign_version_mismatch")
    arm_sha = _field(entry, "arm_config_sha256")
    expected_arm_sha = (manifest.get("arm_config_sha256") or {}).get(arm)
    if arm_sha is None:
        violations.append("identity_arm_config_sha256_missing")
    elif expected_arm_sha is not None and arm_sha != expected_arm_sha:
        violations.append("identity_arm_config_sha256_mismatch")
    if _field(entry, "campaign_id") != manifest.get("campaign_id"):
        violations.append("identity_campaign_id_mismatch")
    if _field(entry, "git_commit") != manifest.get("git_commit"):
        violations.append("identity_git_commit_mismatch")
    if entry.get("legacy_version_fields_missing") is not False:
        violations.append("identity_legacy_version_fields_missing_flag")
    mock_mode = _field(entry, "mock_mode")
    mock_script = _field(entry, "mock_script")
    if expected_mode == "real":
        if mock_mode is not None or mock_script is not None:
            violations.append("identity_real_with_mock_evidence")
        for hit in _mock_artifacts_in(entry):
            violations.append("identity_real_mock_contamination:" + hit)
    elif expected_mode == "mock":
        if mock_mode is None:
            violations.append("identity_mock_mode_missing")
    audit = entry.get("experiment_audit") or {}
    if entry.get("condition") == INVALID_CONDITION or audit.get("valid") is False:
        violations.append("identity_experiment_audit_invalid")
    return violations


def required_evidence_files(task_dir, arm_config):
    """Required on-disk evidence for a completed formal run."""
    task_dir = Path(task_dir)
    arm, cfg, _ = _resolve(arm_config)
    files = ["task.txt", "budget.json", "report.json", "trace.jsonl",
             "memory_retrieval_audit.json"]
    if cfg.get("skills") == "context":
        files.append("skills_injection_proof.json")
    if cfg.get("memory") == "on":
        files.append("search_experience.json")
    for event in load_events(task_dir):
        if event.get("event") == "tool_finished" and event.get("status") == "succeeded":
            result = event.get("result")
            if isinstance(result, str) and result and Path(result).name == result:
                files.append(result)
    return sorted(set(files))


def verify_resume_evidence(task_dir, entry, arm_config, manifest=None,
                           expected_execution_mode=None):
    """Full --resume gate: identity + manifest + evidence files + audit_run().

    ``expected_execution_mode`` binds the stored record to the active campaign
    mode; a missing or mismatched ``execution_mode`` is always rejected.
    """
    task_dir = Path(task_dir)
    violations = []
    expected_mode = expected_execution_mode or (manifest or {}).get("execution_mode")
    if expected_mode is not None:
        if expected_mode not in EXECUTION_MODES:
            violations.append("execution_mode_expected_invalid")
        declared_mode = _field(entry, "execution_mode")
        if declared_mode is None:
            violations.append("execution_mode_missing")
        elif declared_mode != expected_mode:
            violations.append("execution_mode_mismatch")
        if expected_mode == "real":
            if _field(entry, "mock_mode") is not None or _field(entry, "mock_script") is not None:
                violations.append("real_mode_mock_evidence_rejected")
            for rel in ("report.json", "evaluation.json", "repeat_summary.json"):
                payload = _read_json(task_dir / rel)
                if payload is not None and _mock_artifacts_in(payload):
                    violations.append(f"real_mode_mock_artifact_in_{rel}")
        elif expected_mode == "mock" and _field(entry, "mock_mode") is None:
            violations.append("mock_mode_missing_mock_script_proof")
    if manifest is not None:
        violations += identity_violations(entry, manifest)
    fresh_audit = audit_run(task_dir, arm_config)
    if not fresh_audit["valid"]:
        violations += [f"audit_run:{v}" for v in fresh_audit["violations"]]
    recorded_audit = entry.get("experiment_audit") or {}
    if recorded_audit.get("valid") is not True:
        violations.append("recorded_experiment_audit_not_valid")
    if recorded_audit.get("condition") != fresh_audit["condition"]:
        violations.append("recorded_experiment_audit_condition_mismatch")
    if entry.get("condition") != fresh_audit["condition"]:
        violations.append("recorded_condition_mismatch_with_fresh_audit")
    missing = []
    for rel in required_evidence_files(task_dir, arm_config):
        path = task_dir / rel
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(rel)
    if missing:
        violations.append("missing_evidence_files: " + ", ".join(missing))
    report = _read_json(task_dir / "report.json")
    if report is not None and report.get("status") in ("crashed", "failed"):
        violations.append(f"report_status_{report['status']}")
    return {
        "valid": not violations,
        "violations": violations,
        "audit": fresh_audit,
        "missing_evidence_files": missing,
    }


def prepare_rerun_dir(task_dir, failure_root=None):
    """Preserve the invalidated failure scene, then clear stale evidence.

    A re-run appended to a previous trace would double-count proof events and
    fail audit_run(); stale artifacts must be removed after the scene is
    archived so the re-run starts from a clean directory.
    """
    import shutil
    from datetime import datetime, timezone
    task_dir = Path(task_dir)
    run_id = "/".join(task_dir.parts[-3:])
    root = (Path(failure_root) if failure_root is not None
            else task_dir.parent.parent / "resume-failure-scenes")
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    scene = root / (run_id.replace("/", "__") + "-" + stamp)
    if task_dir.is_dir():
        shutil.copytree(task_dir, scene)
        for item in task_dir.iterdir():
            if item.is_file() and item.name != "resume_invalidations.jsonl":
                item.unlink()
            elif item.is_dir():
                shutil.rmtree(item)
    return scene


def build_task_order(task_ids, arms=EXPECTED_ARMS, repeats=3, seed=20261225):
    """Fixed-seed balanced 45-block order: 15 tasks x 4 arms x 3 repeats.

    Each (task_id, repeat) forms a block; the four arms of a block are
    shuffled together and kept adjacent to avoid whole-arm time confounding.
    """
    import random
    rng = random.Random(seed)
    blocks = [(task_id, r) for r in range(1, repeats + 1)
              for task_id in sorted(task_ids)]
    rng.shuffle(blocks)
    order = []
    for block_idx, (task_id, repeat) in enumerate(blocks):
        block_arms = list(arms)
        rng.shuffle(block_arms)
        for arm in block_arms:
            order.append({"index": len(order), "block": block_idx,
                          "task_id": task_id, "repeat": repeat, "arm": arm,
                          "run_id": f"{arm}/{task_id}/r{repeat:02d}"})
    return order


def write_json_atomic(path, payload):
    """Write JSON via temp file + os.replace so partial records never appear."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)
    return path


def refresh_campaign_manifest(root=ROOT, path=CAMPAIGN_MANIFEST_PATH,
                              source_path=SOURCE_MANIFEST_PATH,
                              campaign_version_prefix="g02-frozen-20261225-v2"):
    """Re-freeze source_manifest.json + campaign_manifest.json from live sources.

    Preserves frozen task_order, budget_config and runtime_env; recomputes all
    digests and both mode identity blocks. Use only when explicitly freezing a
    new campaign version, never to silently patch an active campaign.
    """
    root = Path(root)
    source = write_source_manifest(root, source_path)
    manifest = load_manifest(path)
    expected = expected_file_digests(root)
    manifest.update(expected)
    manifest["git_commit"] = GIT_COMMIT_AT_FREEZE
    manifest["git_commit_note"] = (
        "Development provenance of local git HEAD at freeze; chunge has no "
        ".git. Execution identity is proven by source_manifest_sha256.")
    manifest["frozen_at"] = "2026-12-25"
    manifest["source_manifest_path"] = "experiments/agent/source_manifest.json"
    manifest["source_manifest_sha256"] = source["source_manifest_sha256"]
    manifest["mode_identities"] = {}
    for mode, defaults in MODE_IDENTITY_DEFAULTS.items():
        version = f"{campaign_version_prefix}-{mode}"
        identity = dict(expected, campaign_id=defaults["campaign_id"],
                        campaign_version=version, execution_mode=mode,
                        source_manifest_sha256=source["source_manifest_sha256"])
        arm_shas = {arm: compute_arm_config_sha256(arm, identity)
                    for arm in EXPECTED_ARMS}
        manifest["mode_identities"][mode] = {
            "campaign_id": defaults["campaign_id"],
            "campaign_version": version,
            "execution_mode": mode,
            "out_root": defaults["out_root"],
            "permitted_out_roots": list(defaults["permitted_out_roots"]),
            "source_manifest_sha256": source["source_manifest_sha256"],
            "arm_config_sha256": arm_shas,
        }
    real_block = manifest["mode_identities"]["real"]
    manifest["execution_mode"] = "real"
    manifest["campaign_id"] = real_block["campaign_id"]
    manifest["campaign_version"] = real_block["campaign_version"]
    manifest["out_root"] = real_block["out_root"]
    manifest["arm_config_sha256"] = real_block["arm_config_sha256"]
    write_json_atomic(path, manifest)
    return manifest, source


def quarantine_invalid_resume(task_dir, entry, violations):
    """Preserve the failed scene and mark the run INVALID_EXPERIMENT."""
    task_dir = Path(task_dir)
    eval_path = task_dir / "evaluation.json"
    backup = task_dir / "evaluation-before-resume-invalidation.json"
    if eval_path.is_file() and not backup.is_file():
        backup.write_text(eval_path.read_text(encoding="utf-8"), encoding="utf-8")
    quarantine = dict(entry)
    audit = dict(quarantine.get("experiment_audit") or {})
    audit["valid"] = False
    audit["condition"] = INVALID_CONDITION
    audit["violations"] = sorted(set(
        list(audit.get("violations") or []) + ["resume_invalidation"] + list(violations)))
    quarantine["condition"] = INVALID_CONDITION
    quarantine["experiment_audit"] = audit
    quarantine["resume_invalidation_violations"] = list(violations)
    write_json_atomic(eval_path, quarantine)
    with (task_dir / "resume_invalidations.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"run_id": quarantine.get("run_id"),
                             "violations": list(violations)}, ensure_ascii=False) + "\n")
    return quarantine

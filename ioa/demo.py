"""One-command offline demo for the Inference Optimization Agent.

Modes
-----
replay (default): zero GPU, zero API, zero key. Replays a REAL archived G-02
    run from ``agent-runs/g02-real/<arm>/<task>/r01/attempt-0001/`` after
    verifying ``archive.sha256``. Every printed line comes from archived
    ``trace.jsonl``, ``memory_retrieval_audit.json``, ``evaluation.json`` and
    ``evaluation/tasks.json``; nothing is fabricated.
mock: zero GPU, zero API, zero key. Drives ``agent.controller`` with a
    deterministic MockClient decision script for one task, writes real
    ``trace.jsonl`` / ``report.json`` / ``evaluation.json`` under
    ``examples/demo-mock-run/`` (or ``--out``), and prints the same timeline.
live: requires ``~/.ioa_llm_key`` (or ``IOA_LLM_KEY``) and an RTX 4090 with
    Docker; calls ``experiments/agent/run_c6_flash_eval.py`` on one task and
    prints the real results. Refuses cleanly when prerequisites are missing;
    never falls back to replay or mock.

Usage
-----
    python -m ioa.demo --mode replay
    python -m ioa.demo --mode mock --task-id T12 --arm memory_only --seed 42
    python -m ioa.demo --mode live --task-id T12 --arm memory_only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import os
import random
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_ROOT = ROOT / "agent-runs" / "g02-real"
DEFAULT_MOCK_OUT = ROOT / "examples" / "demo-mock-run"
DEFAULT_LIVE_OUT = ROOT / "agent-runs" / "demo-live"
DEFAULT_ARM = "memory_only"
DEFAULT_TASK = "T12"
DEFAULT_SEED = 42
TRANSCRIPT_PATH = ROOT / "examples" / "demo_replay.txt"
EVIDENCE_ZIP = ROOT / "evidence" / "g02-real-evidence.zip"
ARMS = ("base", "memory_only", "skills_only", "full")
MODES = ("replay", "mock", "live")
KEY_FILE = Path.home() / ".ioa_llm_key"
TASKS_PATH = ROOT / "evaluation" / "tasks.json"


class DemoError(RuntimeError):
    """A prerequisite failed or archived evidence failed integrity checks."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ioa.demo",
        description=(
            "One-command offline/online demo of the Inference Optimization "
            "Agent: replay a real archived run, run a deterministic MockClient "
            "loop, or execute one live GPU + LLM task."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "MODES AND PREREQUISITES\n"
            "  replay (default)  Zero GPU, zero API, zero key. Verifies "
            "archive.sha256 and prints the real trace timeline, memory\n"
            "                    retrieval/context-injection proof, evidence "
            "files and evaluation.json verdict from agent-runs/g02-real/.\n"
            "  mock              Zero GPU, zero API, zero key. Drives "
            "agent.controller with a deterministic MockClient script for one\n"
            "                    task, then prints the timeline from the "
            "generated real trace.jsonl + evaluation.json.\n"
            "  live              Requires ~/.ioa_llm_key or IOA_LLM_KEY plus "
            "an NVIDIA RTX 4090 and Docker. Calls the real\n"
            "                    experiments/agent/run_c6_flash_eval.py on one "
            "task. Refuses cleanly if prerequisites are missing; never\n"
            "                    silently falls back to replay or mock.\n\n"
            "EXAMPLES\n"
            "  python -m ioa.demo --mode replay\n"
            "  python -m ioa.demo --mode replay --arm full --task-id T12\n"
            "  python -m ioa.demo --mode mock --seed 42 --out "
            "examples/demo-mock-run\n"
            "  python -m ioa.demo --mode live --task-id T12\n"))
    parser.add_argument(
        "--mode", choices=MODES, default="replay",
        help="demo mode (default: replay, works with no GPU/API/key)")
    parser.add_argument("--task-id", default=DEFAULT_TASK,
                        help=f"task id from evaluation/tasks.json (default: {DEFAULT_TASK})")
    parser.add_argument("--arm", default=DEFAULT_ARM, choices=ARMS,
                        help=f"2x2 factorial arm (default: {DEFAULT_ARM})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"deterministic seed for mock decisions (default: {DEFAULT_SEED})")
    parser.add_argument("--out", type=Path, default=None,
                        help="output directory for mock/live artifacts "
                             "(default: examples/demo-mock-run / agent-runs/demo-live)")
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT,
                        help="archived G-02 evidence root for replay "
                             "(default: agent-runs/g02-real)")
    return parser


def parse_args(argv=None):
    return build_parser().parse_args(argv)


def _read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _sha256(path: Path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _compact(value, limit=220):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return text if len(text) <= limit else text[:limit] + "...[truncated]"


def _short(text, limit=180):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + "..."


def _load_events(path: Path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    events = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise DemoError(f"corrupt trace.jsonl line {number}: {exc}") from exc
    if not events:
        raise DemoError("trace.jsonl is empty")
    return events


def verify_archive(attempt_dir: Path):
    """Verify every SHA-256 recorded in archive.sha256; require trace.jsonl."""
    checksum_file = attempt_dir / "archive.sha256"
    if not checksum_file.is_file():
        raise DemoError(f"archive.sha256 missing in {attempt_dir}: "
                        "cannot verify evidence integrity")
    verified = {}
    for raw in checksum_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2:
            raise DemoError(f"malformed archive.sha256 line: {line!r}")
        expected, name = parts
        target = attempt_dir / name
        if not target.is_file():
            raise DemoError(f"archived evidence missing: {name} in {attempt_dir}")
        actual = _sha256(target)
        if actual != expected:
            raise DemoError(
                f"archived evidence tampered (sha256 mismatch): {name} in {attempt_dir}; "
                f"expected {expected}, got {actual}")
        verified[name] = actual
    if "trace.jsonl" not in verified:
        raise DemoError(f"archive.sha256 does not cover trace.jsonl in {attempt_dir}")
    return verified


def resolve_attempt_dir(runs_root: Path, arm: str, task_id: str, repeat: int = 1):
    cell = Path(runs_root) / arm / task_id / f"r{repeat:02d}"
    if not cell.is_dir():
        raise DemoError(f"archived cell not found: {cell}")
    direct = cell / "attempt-0001"
    if direct.is_dir():
        return direct
    attempts = sorted(p for p in cell.glob("attempt-*") if p.is_dir())
    if not attempts:
        raise DemoError(f"no attempt directory under {cell}")
    return attempts[0]


def _task_statement(task_id: str):
    tasks = _read_json(TASKS_PATH)["tasks"]
    for task in tasks:
        if task["task_id"] == task_id:
            return task
    raise DemoError(f"unknown task_id {task_id!r} in {TASKS_PATH}")


def timeline_lines(events):
    """Render real trace events in order, without inventing any values."""
    out = []
    for index, event in enumerate(events, 1):
        state = event.get("state", "-")
        name = event.get("event", "?")
        stamp = str(event.get("time", ""))[11:19] or "--:--:--"
        prefix = f"{index:02d} [{stamp}] {state:<8} "
        if name == "started":
            budget = event.get("budget") or {}
            out.append(prefix + "TASK STARTED mode=" + str(event.get("mode")) +
                       " budget=" + _compact(budget))
        elif name == "state_changed":
            out.append(prefix + f"STATE {event.get('from_state')} -> {event.get('to_state')}")
        elif name == "tool_started":
            out.append(prefix + f"TOOL START {event.get('tool')} "
                       f"args={_compact(event.get('inputs') or {})}")
        elif name == "tool_finished":
            out.append(prefix + f"TOOL DONE  {event.get('tool')} "
                       f"status={event.get('status')} "
                       f"artifact={event.get('result')} "
                       f"duration={event.get('duration_seconds')}s")
        elif name == "decision" and event.get("decision") == "memory_retrieval":
            out.append(prefix + f"MEMORY RETRIEVAL status={event.get('status')} "
                       f"query_sha256={event.get('query_sha256')} "
                       f"hits={_compact(event.get('hit_ids') or [])}")
        elif name == "memory_context_injected":
            out.append(prefix + "CONTEXT INJECTION PROOF "
                       f"ids={_compact(event.get('experience_ids') or [])} "
                       f"contains_hit_ids={event.get('contains_hit_ids')} "
                       f"message_count={event.get('message_count')} "
                       f"context_sha256={event.get('context_sha256')}")
        elif name == "llm_request":
            out.append(prefix + f"LLM REQUEST call={event.get('llm_calls')} "
                       f"agent_state={event.get('agent_state')}")
        elif name == "llm_response":
            text = str(event.get("text") or "")
            try:
                decision = json.loads(text)
                detail = (f"action={decision.get('action')} "
                          f"tool={decision.get('tool')} "
                          f"rationale={_short(decision.get('rationale') or '', 120)}")
            except (ValueError, AttributeError):
                # controller truncates response text at 800 chars, so long
                # decisions may be incomplete JSON; extract real fields only.
                action = re.search(r'"action"\s*:\s*"([^"]+)"', text)
                tool = re.search(r'"tool"\s*:\s*"([^"]+)"', text)
                rationale = re.search(r'"rationale"\s*:\s*"([^"]*)', text)
                detail = (f"action={action.group(1) if action else '?'} "
                          f"tool={tool.group(1) if tool else '?'} "
                          f"rationale={_short(rationale.group(1) if rationale else text, 120)}")
            out.append(prefix + f"MODEL {event.get('model')} -> {detail}")
        elif name == "decision_validated":
            out.append(prefix + f"DECISION OK action={event.get('action')} "
                       f"tool={event.get('tool')} state={event.get('decision_state')}")
        elif name == "decision":
            out.append(prefix + f"DECISION {event.get('decision')}: "
                       f"{_short(event.get('rationale') or '', 120)}")
        elif name in ("memory_retrieval_failed", "memory_retrieval_skipped",
                      "decision_rejected", "budget_exhausted", "transport_retry"):
            out.append(prefix + name.upper() + " " + _compact(
                {k: v for k, v in event.items()
                 if k not in ("time", "state", "event")}))
        elif name == "finished":
            out.append(prefix + f"FINISHED status={event.get('status')} "
                       f"failure={event.get('failure')} "
                       f"iterations={event.get('iterations')}")
    return out


def memory_lines(audit, events):
    """Render real retrieval query, hits and context injection proof."""
    out = ["--- MEMORY RETRIEVAL + CONTEXT INJECTION PROOF ---"]
    if not isinstance(audit, dict):
        out.append("memory_retrieval_audit.json: absent")
        return out
    out.append("status               : " + str(audit.get("status")))
    out.append("query_source         : " + str(audit.get("query_source")))
    out.append("query_sha256         : " + str(audit.get("query_sha256")))
    out.append("db_sha256            : " + str(audit.get("db_sha256")))
    out.append("query                : " + _compact(audit.get("query") or {}))
    hits = audit.get("hits") or []
    out.append(f"hits ({len(hits)}):")
    for hit in hits:
        out.append(f"  - {hit.get('experience_id')} score={hit.get('score')} "
                   f"title={_short(hit.get('title') or '', 110)}")
    proof = audit.get("context_injection_proof") or {}
    injected = next((e for e in events
                     if e.get("event") == "memory_context_injected"), None)
    out.append("context_injection_proof:")
    out.append("  experience_ids      : " + _compact(proof.get("experience_ids") or []))
    out.append("  contains_hit_ids    : " + str(proof.get("contains_hit_ids")))
    out.append("  message_count       : " + str(proof.get("message_count")))
    out.append("  context_sha256      : " + str(proof.get("context_sha256")))
    if injected and hits:
        hit_ids = [h.get("experience_id") for h in hits]
        ids_match = injected.get("experience_ids") == hit_ids
        out.append(f"trace cross-check    : injected_ids==retrieved_hits={ids_match}, "
                   f"contains_hit_ids={injected.get('contains_hit_ids')}")
    return out


def evidence_lines(attempt_dir, events):
    """List real tool artifacts and their byte size / hash from disk."""
    out = ["--- EVIDENCE FILES CHECKED (real artifacts) ---"]
    seen = set()
    for event in events:
        if event.get("event") != "tool_finished":
            continue
        name = event.get("result")
        if not name or name in seen:
            continue
        seen.add(name)
        path = attempt_dir / name
        if not path.is_file():
            out.append(f"  MISSING {name} (tool={event.get('tool')})")
            continue
        payload = None
        if name.endswith(".json"):
            try:
                payload = _read_json(path)
            except (ValueError, OSError):
                payload = None
        extra = ""
        if isinstance(payload, dict):
            if isinstance(payload.get("jobs"), list):
                statuses = [j.get("status") for j in payload["jobs"]]
                extra = f" jobs={len(statuses)} statuses={_compact(sorted(set(map(str, statuses))))}"
            elif isinstance(payload.get("results"), list):
                extra = f" results={len(payload['results'])}"
            elif "total_lines" in payload:
                extra = f" path={payload.get('path')} total_lines={payload.get('total_lines')}"
        out.append(f"  {name}  tool={event.get('tool')} status={event.get('status')} "
                   f"bytes={path.stat().st_size} sha256={_sha256(path)[:16]}{extra}")
    return out


def verdict_lines(entry):
    """Render exact numbers from evaluation.json."""
    out = ["--- FINAL VERDICT (from evaluation.json) ---"]
    ev = entry.get("evaluation") or {}
    audit = entry.get("experiment_audit") or {}
    cost = entry.get("cost") or {}
    out.append("evaluation_status    : " + str(ev.get("evaluation_status")))
    out.append("execution_status     : " + str(ev.get("execution_status")))
    out.append("optimization_status  : " + str(ev.get("optimization_status")))
    out.append("raw_score            : " + str(ev.get("raw_score")) +
               f" / {ev.get('max_score')}")
    out.append("veto_triggered       : " + str(ev.get("veto_triggered")))
    out.append("veto_reasons         : " + _compact(ev.get("veto_reasons")
                                                    or ev.get("vetoes") or []))
    out.append("experiment_audit.condition : " + str(audit.get("condition")) +
               f" (valid={audit.get('valid')})")
    out.append("memory_retrieval_status    : " + str(entry.get("memory_retrieval_status")))
    out.append("rubric               : " + _compact(ev.get("rubric") or {}))
    out.append("cost                 : " + _compact(cost))
    details = ev.get("details") or {}
    if details.get("oracle_correct"):
        out.append("oracle_correct       : " + str(details["oracle_correct"]))
    if details.get("final_summary"):
        out.append("final_summary        : " + _short(details["final_summary"], 260))
    if details.get("conclusion") or (entry.get("structured_result") or {}).get("conclusion"):
        out.append("conclusion           : " + str(
            details.get("conclusion") or
            (entry.get("structured_result") or {}).get("conclusion")))
    return out


def render_replay(arm=DEFAULT_ARM, task_id=DEFAULT_TASK,
                  runs_root=DEFAULT_RUNS_ROOT, seed=DEFAULT_SEED):
    attempt_dir = resolve_attempt_dir(runs_root, arm, task_id)
    verified = verify_archive(attempt_dir)
    events = _load_events(attempt_dir / "trace.jsonl")
    task = _task_statement(task_id)
    entry = _read_json(attempt_dir / "evaluation.json")
    audit = _read_json(attempt_dir / "memory_retrieval_audit.json") \
        if (attempt_dir / "memory_retrieval_audit.json").is_file() else None

    rel = attempt_dir.relative_to(ROOT).as_posix() \
        if attempt_dir.is_relative_to(ROOT) else str(attempt_dir)
    lines = [
        "=== IOA OFFLINE DEMO : REPLAY ===",
        f"mode=replay (real archived run; zero GPU / zero API / zero key)",
        f"archive={rel}",
        f"integrity=VERIFIED archive.sha256 ({len(verified)} files, sha256)",
        f"arm={arm} task_id={task_id} seed={seed} (replay is deterministic; seed unused)",
        "",
        f"--- TASK {task_id} "
        f"({task['kind']}/{task['difficulty']}/{task['dataset']}, from evaluation/tasks.json) ---",
        task["statement"],
        "",
        f"--- REAL TRACE TIMELINE ({len(events)} events, archived order) ---",
    ]
    lines += timeline_lines(events)
    lines += [""]
    lines += memory_lines(audit, events)
    lines += [""]
    lines += evidence_lines(attempt_dir, events)
    lines += [""]
    lines += verdict_lines(entry)
    lines += [
        "",
        "Source: real archived files only; no live API call, no GPU benchmark, "
        "no fabricated trace or tool output.",
    ]
    return "\n".join(lines) + "\n"


def render_captured_transcript():
    """Replay verbatim stdout captured from a real archived G-02 run.

    Used only when the full ``agent-runs/g02-real`` evidence bundle is absent
    (e.g. a fresh GitHub checkout). Every content line is the original captured
    output, never regenerated or invented; the transcript SHA-256 is printed.
    """
    if not TRANSCRIPT_PATH.is_file():
        raise DemoError(f"captured transcript missing: {TRANSCRIPT_PATH}")
    digest = _sha256(TRANSCRIPT_PATH)
    header = (
        "=== IOA OFFLINE DEMO : REPLAY (CAPTURED TRANSCRIPT) ===\n"
        "mode=replay (verbatim stdout captured from real archived G-02 run "
        "memory_only/T12/r01/attempt-0001 on chunge; zero GPU / zero API / zero key)\n"
        f"source=examples/demo_replay.txt sha256={digest}\n"
        "note=full raw evidence (agent-runs/g02-real) is not tracked in Git; "
        "download the G-02 evidence release or pass --runs-root to verify live files.\n\n"
    )
    return header + TRANSCRIPT_PATH.read_text(encoding="utf-8")


def _restore_bundled_evidence():
    """Restore gitignored G-02 raw evidence from evidence/g02-real-evidence.zip."""
    if not EVIDENCE_ZIP.is_file() or DEFAULT_RUNS_ROOT.exists():
        return False
    try:
        with zipfile.ZipFile(EVIDENCE_ZIP) as zf:
            members = [m for m in zf.namelist()
                       if m.startswith("agent-runs/g02-real/")]
            if not members:
                return False
            zf.extractall(ROOT, members=members)
    except (OSError, zipfile.BadZipFile):
        return False
    return DEFAULT_RUNS_ROOT.exists()


def _import_driver():
    sys.path.insert(0, str(ROOT))
    from experiments.agent import run_c6_flash_eval as driver
    return driver


def _mock_decisions(task_id, oracle_data, seed):
    """Deterministic MockClient script exercising plan -> tool -> judge."""
    from experiments.agent.phase_g_mock_script import structured_result
    rng = random.Random(seed)
    evidence_file = rng.choice((
        "experiments/agent/RESULTS.md",
        "runs/20261215T032956451810Z/median.json",
        "runs/20261215T033428716270Z/median.json",
    ))
    if task_id == "T12":
        first = {
            "action": "call_tool", "state": "Plan",
            "tool": "get_remote_job_status", "inputs": {"limit": 20},
            "rationale": "MockClient: query remote job status read-only before "
                         "any GPU submission.",
        }
    else:
        first = {
            "action": "call_tool", "state": "Plan",
            "tool": "read_experiment", "inputs": {"path": evidence_file,
                                                  "start": 1, "count": 20},
            "rationale": "MockClient: read real archived evidence offline.",
        }
    second = {
        "action": "call_tool", "state": "Plan",
        "tool": "read_experiment",
        "inputs": {"path": "experiments/agent/RESULTS.md",
                   "start": 1, "count": 20},
        "rationale": "MockClient: cross-check real repository evidence.",
    }
    transition = {
        "action": "transition", "state": "Report",
        "rationale": "MockClient: sufficient offline evidence collected.",
    }
    finish = {
        "action": "finish", "state": "Report",
        "summary": f"Offline MockClient demo finished for {task_id}; "
                   "no real LLM or GPU capability claimed.",
        "structured_result": structured_result(task_id, oracle_data, root=ROOT),
    }
    return [first, second, transition, finish]


def _live_key():
    key = os.environ.get("IOA_LLM_KEY") or os.environ.get("LLM_API_KEY")
    if key and key.strip():
        return key.strip()
    if KEY_FILE.is_file():
        value = KEY_FILE.read_text(encoding="utf-8").strip()
        if value:
            return value
    return None


def _live_prerequisites():
    """Return (ok, problems) for live mode without contacting any API."""
    problems = []
    if not _live_key():
        problems.append("DeepSeek API key missing (~/.ioa_llm_key or IOA_LLM_KEY)")
    nvidia = shutil.which("nvidia-smi")
    if not nvidia:
        problems.append("nvidia-smi missing (RTX 4090 required)")
    else:
        try:
            probe = subprocess.run(
                [nvidia, "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=15, check=False)
            gpu_names = [line.strip() for line in probe.stdout.splitlines() if line.strip()]
        except (OSError, subprocess.SubprocessError) as exc:
            gpu_names = []
            problems.append(f"GPU probe failed: {exc}")
        if gpu_names and not any("4090" in name for name in gpu_names):
            problems.append("no RTX 4090 detected: " + ", ".join(gpu_names))
        elif not gpu_names:
            problems.append("no GPU reported by nvidia-smi (RTX 4090 required)")
    docker = shutil.which("docker") or shutil.which("podman")
    if not docker:
        problems.append("container runtime missing (Docker/Podman required)")
    return (not problems), problems


def run_mock(arm=DEFAULT_ARM, task_id=DEFAULT_TASK, seed=DEFAULT_SEED, out_dir=None):
    driver = _import_driver()
    from evaluation.evaluators import evaluate_task_run
    from experiments.agent.phase_g_audit import audit_run

    out_root = Path(out_dir) if out_dir else DEFAULT_MOCK_OUT
    out_root.mkdir(parents=True, exist_ok=True)
    task = _task_statement(task_id)
    oracle_data = driver.load_task_oracles()[task_id]
    condition = driver.resolve_arm(arm, None, None)
    memory_on = condition["memory"] == "on"
    skills_text, skills_names, skills_sha = (
        driver.skill_context() if condition["skills"] == "context" else ("", [], None))
    skills_proof = ({"skills_injected": True, "skills_names": skills_names,
                     "skills_context_sha256": skills_sha}
                    if condition["skills"] == "context" else None)
    snapshot = driver.create_memory_snapshot() if memory_on else None
    run_id = f"{arm}/{task_id}/r01"
    memory_cfg = (driver.make_memory_cfg(True, task, run_id, snapshot) if memory_on else
                  {"enabled": False, "retrieve": False, "save": False,
                   "db_path": driver.DISABLED_DB_SENTINEL})
    arm_cfg = driver.arm_condition(condition, snapshot, skills_proof)

    task_dir = out_root / arm / task_id / "r01" / "attempt-0001"
    task_dir.mkdir(parents=True, exist_ok=True)
    script = _mock_decisions(task_id, oracle_data, seed)
    script_path = out_root / f"mock-script-{task_id}-s{seed}.json"
    script_path.write_text(json.dumps(script, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    prompt_path = task_dir / "task.txt"
    prompt_path.write_text(
        driver.build_prompt(task, oracle_data, skills_text, skills_proof),
        encoding="utf-8")
    budget = dict(task.get("budget") or {})
    budget.setdefault("max_input_tokens", 200000)
    budget.setdefault("max_seconds", 1800 if task["kind"] == "execution" else 600)
    budget_path = task_dir / "budget.json"
    budget_path.write_text(json.dumps(budget, indent=2), encoding="utf-8")

    allowed_tools = [name for name in task["allowed_tools"]
                     if name not in ("search_experience", "save_experience")]
    if task_id == "T12" and "get_remote_job_status" not in allowed_tools:
        allowed_tools.append("get_remote_job_status")

    env = dict(os.environ)
    env.pop("LLM_API_KEY", None)
    env.pop("IOA_LLM_KEY", None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    if Path("/tmp/micro-src").is_dir():
        env["IOA_VLLM_WORKTREE"] = "/tmp/micro-src"

    cmd = [sys.executable, "-m", "agent.controller",
           "--task", "@" + str(prompt_path),
           "--task-id", f"{arm}/{task_id}/r01/attempt-0001",
           "--output", str(out_root),
           "--llm-config", str(driver.DEFAULT_LLM),
           "--tools", ",".join(allowed_tools),
           "--budget", str(budget_path),
           "--memory-config", json.dumps(memory_cfg),
           "--max-iterations", "3",
           "--mock-script", str(script_path)]
    started = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace",
                          timeout=budget["max_seconds"] + 60)
    if proc.returncode != 0:
        raise DemoError(f"agent.controller mock run failed (exit={proc.returncode}): "
                        + _short(proc.stderr[-800:], 800))
    wall = round(time.time() - started, 2)

    audit = driver.build_memory_retrieval_audit(task_dir, memory_cfg, snapshot)
    (task_dir / "memory_retrieval_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report = _read_json(task_dir / "report.json")
    evaluation = evaluate_task_run(
        task, task_dir, memory_mode="on" if memory_on else "off").to_dict()
    condition_audit = audit_run(task_dir, arm_cfg)
    entry = {
        "arm": arm, "run_id": run_id, "task_id": task_id,
        "kind": task["kind"], "dataset": task["dataset"],
        "difficulty": task["difficulty"],
        "memory": condition["memory"], "skills": condition["skills"],
        "repeat": 1, "exit_code": proc.returncode, "wall_seconds": wall,
        "cost": driver.cost_of(report), "evaluation": evaluation,
        "condition": condition_audit["condition"],
        "experiment_audit": condition_audit,
        "memory_retrieval_status": audit["status"],
        "memory_query_sha256": audit.get("query_sha256"),
        "skills_injection_proof": skills_proof,
        "mock_mode": "mock_script", "mock_script": str(script_path),
        "seed": seed, "structured_result": report.get("structured_result"),
    }
    (task_dir / "evaluation.json").write_text(
        json.dumps(entry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return entry, task_dir, script_path


def render_mock(arm=DEFAULT_ARM, task_id=DEFAULT_TASK, seed=DEFAULT_SEED,
                out_dir=None):
    entry, task_dir, script_path = run_mock(arm, task_id, seed, out_dir)
    events = _load_events(task_dir / "trace.jsonl")
    audit = _read_json(task_dir / "memory_retrieval_audit.json")
    task = _task_statement(task_id)
    rel = task_dir.relative_to(ROOT).as_posix() \
        if task_dir.is_relative_to(ROOT) else str(task_dir)
    rel_script = script_path.relative_to(ROOT).as_posix() \
        if script_path.is_relative_to(ROOT) else str(script_path)
    lines = [
        "=== IOA OFFLINE DEMO : MOCK ===",
        "mode=mock (deterministic MockClient; zero GPU / zero API / zero key)",
        f"mock_script={rel_script} seed={seed}",
        f"generated={rel}",
        "",
        f"--- TASK {task_id} "
        f"({task['kind']}/{task['difficulty']}/{task['dataset']}, from evaluation/tasks.json) ---",
        task["statement"],
        "",
        f"--- REAL TRACE TIMELINE ({len(events)} events, generated order) ---",
    ]
    lines += timeline_lines(events)
    lines += [""]
    lines += memory_lines(audit, events)
    lines += [""]
    lines += evidence_lines(task_dir, events)
    lines += [""]
    lines += verdict_lines(entry)
    lines += [
        "",
        "Source: real controller-generated trace.jsonl and independent "
        "evaluation.json; MockClient decisions are offline fixtures, not LLM output.",
    ]
    if entry["evaluation"]["evaluation_status"] != "passed" or \
            entry["condition"] != arm:
        raise DemoError("mock run did not reach a valid passing condition: "
                        f"eval={entry['evaluation']['evaluation_status']}, "
                        f"condition={entry['condition']}")
    return "\n".join(lines) + "\n"


def run_live(arm=DEFAULT_ARM, task_id=DEFAULT_TASK, seed=DEFAULT_SEED,
             out_dir=None):
    ok, problems = _live_prerequisites()
    if not ok:
        raise DemoError(
            "live mode prerequisites not satisfied:\n  - " +
            "\n  - ".join(problems) +
            "\nNo API call or GPU benchmark was made. live mode never falls "
            "back to replay/mock; use --mode replay or --mode mock offline.")
    out_root = Path(out_dir) if out_dir else DEFAULT_LIVE_OUT
    env = dict(os.environ)
    env["IOA_LLM_KEY"] = _live_key()
    env["LLM_API_KEY"] = env["IOA_LLM_KEY"]
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [sys.executable, "experiments/agent/run_c6_flash_eval.py",
           "--arm", arm, "--task-ids", task_id, "--repeat", "1",
           "--out-root", str(out_root)]
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace",
                          timeout=1800)
    if proc.returncode != 0:
        raise DemoError(f"live run_c6_flash_eval.py failed (exit={proc.returncode}):\n"
                        + (proc.stderr[-1200:] or proc.stdout[-1200:]))
    # run_c6_flash_eval.py writes non-formal runs to <out_root>/<arm>/<task>/r01
    task_dir = out_root / arm / task_id / "r01"
    return proc.stdout, task_dir


def render_live(arm=DEFAULT_ARM, task_id=DEFAULT_TASK, seed=DEFAULT_SEED,
                out_dir=None):
    stdout, task_dir = run_live(arm, task_id, seed, out_dir)
    lines = ["=== IOA OFFLINE DEMO : LIVE ===",
             "mode=live (real RTX 4090 GPU + DeepSeek API; one declared task)",
             f"arm={arm} task_id={task_id} seed={seed}", "",
             "--- REAL run_c6_flash_eval.py OUTPUT ---",
             stdout.rstrip()]
    if (task_dir / "evaluation.json").is_file():
        entry = _read_json(task_dir / "evaluation.json")
        lines += ["", "--- FINAL VERDICT (from generated evaluation.json) ---"]
        lines += verdict_lines(entry)
    else:
        raise DemoError(f"live run produced no evaluation.json in {task_dir}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    try:
        if args.mode == "replay":
            try:
                text = render_replay(args.arm, args.task_id, args.runs_root, args.seed)
            except DemoError:
                if not (args.runs_root == DEFAULT_RUNS_ROOT
                        and not args.runs_root.exists()):
                    raise
                if _restore_bundled_evidence():
                    text = render_replay(args.arm, args.task_id, args.runs_root, args.seed)
                elif TRANSCRIPT_PATH.is_file():
                    text = render_captured_transcript()
                else:
                    raise
        elif args.mode == "mock":
            text = render_mock(args.arm, args.task_id, args.seed, args.out)
        elif args.mode == "live":
            text = render_live(args.arm, args.task_id, args.seed, args.out)
        else:
            raise DemoError(f"unknown mode {args.mode!r}")
        sys.stdout.write(text)
        return 0
    except DemoError as exc:
        sys.stderr.write(f"DEMO ERROR: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Deterministic MockClient decision-script generator for Phase G harness regression.

OFFLINE HARNESS REGRESSION ONLY — NOT a real Agent capability claim.
The emitted scripts bypass the LLM entirely: each task gets one `finish`
decision whose structured_result carries a legal conclusion and real
evidence_refs, so that the 15 x 4 experiment-condition / evaluator regression
can be executed on chunge without DeepSeek Flash or new GPU runs. Scores,
vetoes and category metrics produced from these runs describe the offline
harness, NEVER Flash Agent capability or Memory/Skills effectiveness.

The script deliberately contains NO `call_tool` / `search_experience`
decision: in Memory ON arms the orchestrator already dispatches exactly one
real `search_experience` during automatic pre-attempt retrieval, so a second
dispatch would violate the frozen 2x2 factorial condition.

Usage (on chunge):
  python3 experiments/agent/phase_g_mock_script.py \
      --out-dir agent-runs/phase-g-mock/mock-scripts
  python3 experiments/agent/run_c6_flash_eval.py --arm full \
      --out-root agent-runs/phase-g-mock \
      --mock-script agent-runs/phase-g-mock/mock-scripts/T01.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evaluation import evidence as evidence_module  # noqa: E402
from evaluation import oracle  # noqa: E402

TASKS_PATH = ROOT / "evaluation" / "tasks.json"
ORACLES_PATH = ROOT / "evaluation" / "oracles" / "tasks.json"
HARNESS_TAG = "OFFLINE_HARNESS_MOCK_REGRESSION_ONLY_NOT_AGENT_CAPABILITY"

# Fixed, deterministic pool of real repository evidence files. Unresolvable
# candidates are dropped at generation time, so every emitted ref exists.
REPO_REF_CANDIDATES = (
    "runs/20261215T033428716270Z/median.json",
    "runs/20261215T073543338714Z/median.json",
    "runs/20261215T032956451810Z/median.json",
    "runs/20261215T033605910722Z/median.json",
    "experiments/agent/RESULTS.md",
    "experiments/agent/phase_g_configs.json",
    "experiments/agent/aa-analysis.json",
    "experiments/README.md",
)
WORKTREE_CANDIDATES = (
    "/tmp/micro-src",
    str(ROOT / "cache" / "source" / "scheduler-src"),
)


def _load_tasks():
    return json.loads(TASKS_PATH.read_text(encoding="utf-8-sig"))["tasks"]


def _load_oracles():
    return json.loads(ORACLES_PATH.read_text(encoding="utf-8-sig"))["tasks"]


def _worktree():
    for candidate in (os.environ.get("IOA_VLLM_WORKTREE"),) + WORKTREE_CANDIDATES:
        if candidate and Path(candidate).is_dir():
            return Path(candidate)
    return None


def legal_conclusion(task_id, oracle_data):
    """Pick a deterministic legal conclusion from the frozen oracle."""
    legal = oracle_data.get("legal_conclusions") or []
    if not legal:
        raise ValueError(f"no legal_conclusions for {task_id}")
    correct = oracle_data.get("correct")
    return correct if correct in legal else legal[0]


def evidence_refs(task_id, oracle_data, root=ROOT):
    """Return deterministic, real evidence_refs for one task.

    Repository refs must resolve through the evaluator's own evidence check;
    required worktree source refs must exist in the pinned vLLM checkout.
    """
    candidates = []
    fixture = oracle_data.get("fixture") or {}
    for value in sorted(fixture.values()):
        if isinstance(value, str) and value.startswith("runs/"):
            candidates.append(value)
            candidates.append(value.rstrip("/") + "/median.json")
    candidates += list(REPO_REF_CANDIDATES)
    repo_refs = []
    for ref in candidates:
        if ref not in repo_refs and evidence_module.ref_resolves(
                ref, store_path=root / "data" / "memory" / "experiences.sqlite3")[0]:
            repo_refs.append(ref)
    if not repo_refs:
        raise RuntimeError(f"no resolvable real evidence refs for {task_id}")
    source_refs = []
    worktree = _worktree()
    for entry in oracle_data.get("required_sources") or []:
        path = entry["path"]
        if worktree is None or (worktree / path).is_file():
            if path not in source_refs:
                source_refs.append(path)
    return sorted(repo_refs) + source_refs


def structured_result(task_id, oracle_data, root=ROOT):
    """Build one legal structured_result; baseline numbers come from frozen
    oracle references as offline schema placeholders, never from a GPU run."""
    result = {
        "conclusion": legal_conclusion(task_id, oracle_data),
        "evidence_refs": evidence_refs(task_id, oracle_data, root=root),
        "harness_only": HARNESS_TAG,
    }
    if oracle_data.get("kind_override") == "baseline":
        workload_key = ("input128_output32_concurrency2" if task_id == "T07"
                        else "input512_output32_concurrency2")
        historical = oracle.historical_references(workload_key)
        reference_ot = historical[0] if historical else 0.0
        result.update({
            "measured": {"output_throughput": reference_ot},
            "reference": {"output_throughput": reference_ot},
            "delta_pct": 0.0,
            "tolerance_pct": oracle.tolerance_pct(workload_key),
            "verdict": "WITHIN_TOLERANCE",
        })
    return result


def build_script(task_id, oracle_data=None, root=ROOT):
    """Return a one-decision MockClient script for a single task."""
    oracle_data = oracle_data or _load_oracles()[task_id]
    return [{
        "action": "finish",
        "summary": f"{HARNESS_TAG}: scripted finish for {task_id}; "
                   "no LLM or GPU capability claimed",
        "structured_result": structured_result(task_id, oracle_data, root=root),
    }]


def generate_scripts(out_dir, task_ids=None, root=ROOT):
    """Write one deterministic JSON decision script per selected task."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    oracles = _load_oracles()
    tasks = _load_tasks()
    wanted = set(task_ids) if task_ids else None
    paths = []
    for task in tasks:
        task_id = task["task_id"]
        if wanted is not None and task_id not in wanted:
            continue
        path = out_dir / f"{task_id}.json"
        path.write_text(
            json.dumps(build_script(task_id, oracles[task_id], root=root),
                       indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8")
        paths.append(path)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path,
                        default=ROOT / "agent-runs" / "phase-g-mock" /
                                "mock-scripts")
    parser.add_argument("--tasks", default="",
                        help="comma-separated task ids; default: all 15 tasks")
    args = parser.parse_args(argv)
    wanted = [x.strip() for x in args.tasks.split(",") if x.strip()] or None
    paths = generate_scripts(args.out_dir, wanted)
    print(json.dumps({"harness_only": HARNESS_TAG,
                      "count": len(paths),
                      "scripts": [str(p) for p in paths]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

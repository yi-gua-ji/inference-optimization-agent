"""B6-05 driver: run the three benchmark tasks N times with one model config
and aggregate outcome metrics into a results JSON.

Usage:
    python experiments/agent/run_b6_05.py --model flash --repeats 3

Scenarios reuse the task files from B6-02/03/04. Every run writes its own
agent-runs/<task-id>/ directory (report.json keeps final_summary, budget and
usage); the summary aggregates status, decisions, tokens and duration, and
runs the B6-03 scorer for baseline-reproduction runs. Experiences are never
written (save=false) so runs cannot contaminate each other.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "experiments" / "agent"

SCENARIOS = {
    "analysis": {
        "task": EXPERIMENTS / "b6-02-task.txt",
        "tools": "search_experience,read_experiment",
        "budget": EXPERIMENTS / "b6-02-budget.json",
        "memory": EXPERIMENTS / "b6-02-memory.json",
        "execution": None,
    },
    "baseline": {
        "task": EXPERIMENTS / "b6-03-task.txt",
        "tools": "search_experience,read_experiment,run_benchmark,compare_experiments",
        "budget": EXPERIMENTS / "b6-03-budget.json",
        "memory": EXPERIMENTS / "b6-03-memory.json",
        "execution": EXPERIMENTS / "b6-03-execution.json",
    },
    "correction": {
        "task": EXPERIMENTS / "b6-04a-task.txt",
        "tools": "search_experience,read_experiment,compare_experiments",
        "budget": EXPERIMENTS / "b6-04-budget.json",
        "memory": EXPERIMENTS / "b6-04-memory.json",
        "execution": None,
    },
}


def run_one(scenario, config, task_id):
    spec = SCENARIOS[scenario]
    command = [
        sys.executable, "-m", "agent.controller",
        "--task", f"@{spec['task']}",
        "--task-id", task_id,
        "--llm-config", str(config),
        "--tools", spec["tools"],
        "--max-iterations", "2",
        "--budget", str(spec["budget"]),
        "--memory-config", str(spec["memory"]),
    ]
    if spec["execution"]:
        command += ["--execution-config", str(spec["execution"])]
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    completed = subprocess.run(command, cwd=ROOT, env=env,
                               capture_output=True, text=True,
                               encoding="utf-8", errors="replace",
                               timeout=2700)
    report_path = ROOT / "agent-runs" / task_id / "report.json"
    report = (json.loads(report_path.read_text(encoding="utf-8"))
              if report_path.is_file() else {"status": "crashed"})
    entry = {"task_id": task_id, "exit_code": completed.returncode}
    for key in ("status", "failure", "final_summary", "model_requested",
                "model_actual"):
        entry[key] = report.get(key)
    budget = report.get("budget_usage") or {}
    for key in ("llm_calls", "tool_calls", "benchmark_calls", "input_tokens",
                "invalid_decisions", "elapsed_seconds"):
        entry[key] = budget.get(key)
    usage = report.get("llm_usage") or {}
    entry["output_tokens"] = usage.get("output_tokens")
    if scenario == "baseline" and report.get("status") in ("finished", "accepted"):
        scorer = subprocess.run(
            [sys.executable, str(EXPERIMENTS / "score_b6_03.py"),
             str(ROOT / "agent-runs" / task_id)],
            cwd=ROOT, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=120)
        try:
            entry["score"] = json.loads(scorer.stdout)
        except json.JSONDecodeError:
            entry["score_error"] = scorer.stdout[-400:] + scorer.stderr[-400:]
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["flash", "pro"], default="flash")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    args = parser.parse_args()
    config = EXPERIMENTS / f"llm-deepseek-{args.model}.json"
    results = []
    for scenario in args.scenarios:
        for repeat in range(1, args.repeats + 1):
            task_id = f"b6-05-{args.model}-{scenario}-{repeat:02d}"
            print(f"[b6-05] running {task_id} ...", flush=True)
            entry = run_one(scenario, config, task_id)
            print(f"[b6-05] {task_id}: status={entry['status']} "
                  f"llm={entry.get('llm_calls')} tools={entry.get('tool_calls')} "
                  f"invalid={entry.get('invalid_decisions')} "
                  f"score={(entry.get('score') or {}).get('score')}", flush=True)
            results.append(entry)
    summary = {"model": args.model, "repeats": args.repeats,
               "results": results}
    out = EXPERIMENTS / f"b6-05-{args.model}-results.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"[b6-05] summary written to {out}", flush=True)


if __name__ == "__main__":
    main()

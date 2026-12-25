# Phase G-01 Commit 4 — MockClient full-task four-arm regression

**OFFLINE HARNESS REGRESSION ONLY — NOT real DeepSeek Flash results and NOT a
real Agent capability claim.** All 60 runs used `agent.llm.mock_client.MockClient`
via `agent.controller --mock-script`; each script emits a single `finish`
decision with a legal conclusion and real `evidence_refs`. No LLM API call, no
new GPU benchmark, and no `search_experience` decision was scripted. Scores,
vetoes and seven-category metrics below validate the experiment-condition and
evaluator plumbing only; they must never be cited as Memory/Skills effectiveness.

Executed on `chunge` under `~/experiments/inference-optimization-agent`;
Windows used only for editing, `scp` and git commit. `evaluation/tasks.json`,
`evaluation/oracles/tasks.json` and historical `agent-runs/c6-eval/` v1–v4 raw
data were not modified.

## Commands

```bash
source .venv/bin/activate
python3 experiments/agent/phase_g_mock_script.py \
    --out-dir agent-runs/phase-g-mock/mock-scripts
for arm in base memory_only skills_only full; do
  python3 experiments/agent/run_c6_flash_eval.py \
      --arm "$arm" --out-root agent-runs/phase-g-mock \
      --mock-script agent-runs/phase-g-mock/mock-scripts
done
python3 experiments/agent/compare_c6_arms.py \
    --arms base,memory_only,skills_only,full \
    --out-root agent-runs/phase-g-mock \
    --out-name PHASE_G_MOCK_COMPARISON
python3 -m unittest discover -q
```

## Exact counts from real artifacts (60 `evaluation.json` files)

Source of truth: `agent-runs/phase-g-mock/<arm>/<task_id>/r01/evaluation.json`,
`trace.jsonl`, `task.txt`, `memory_retrieval_audit.json`,
`skills_injection_proof.json`, `report.json`, and
`agent-runs/phase-g-mock/<arm>/ARM_RESULTS.json`.

| Check | base | memory_only | skills_only | full |
|---|---:|---:|---:|---:|
| runs (`evaluation.json`) | 15 | 15 | 15 | 15 |
| `experiment_audit.condition == arm` (VALID) | 15 | 15 | 15 | 15 |
| `INVALID_EXPERIMENT` | 0 | 0 | 0 | 0 |
| `mock_mode == "mock_script"` in `evaluation.json` | 15 | 15 | 15 | 15 |
| `mock_mode == "mock_script"` in `ARM_RESULTS.json` | 1 | 1 | 1 | 1 |
| `search_experience` / `save_experience` tool events | 0 | 30 | 0 | 30 |
| `memory_retrieval*` / `memory_save*` decisions | 0 | 15 | 0 | 15 |
| `memory_retrieval` decisions | 0 | 15 | 0 | 15 |
| `memory_retrieval_skipped` decisions | 0 | 0 | 0 | 0 |
| `memory_context_injected` events | 0 | 13 | 0 | 13 |
| real `search_experience` started / succeeded | 0 / 0 | 15 / 15 | 0 / 0 | 15 / 15 |
| `db_sha256` matches frozen snapshot | 0 | 15 | 0 | 15 |
| `skills_context_sha256` matches frozen policy | 0 | 0 | 15 | 15 |
| Skills marker in prompt/trace (OFF arms must be 0) | 0 | 0 | 15 | 15 |

- **Validity:** 60/60 `experiment_audit.condition == "VALID"` (arm name),
  zero `INVALID_EXPERIMENT`; comparator
  `validation = {"strict_pairing": "passed", "duplicates": 0,
  "missing_cells": 0, "contamination": 0}` and
  `invalid_experiment_runs` empty for all four arms.
- **Memory OFF arms (`base`, `skills_only`, 30 runs):** 0 `search_experience` /
  `save_experience` tool events, 0 `memory_retrieval*` decisions,
  0 `memory_context_injected` events, 0 live experience DB path markers
  (`experiences.sqlite3`, `data/memory/`, `__memory_disabled_nonexistent__`)
  in `trace.jsonl`; `memory_retrieval_audit.status == "memory_off"` in 30/30.
- **Memory ON arms (`memory_only`, `full`, 30 runs):** 30/30 real
  `memory_retrieval` decisions with one `search_experience` started+succeeded,
  0 `memory_retrieval_skipped` / `memory_retrieval_failed`;
  `db_sha256 == 8a843d1a2872e2cf342e378929668b39e3f8f3b3921d628fe55498c2230bffd6`
  (frozen read-only snapshot `data/memory/snapshots/experiences-8a843d1a2872.sqlite3`)
  in 30/30. 26/30 had non-empty hits (13 per arm); T04 and T06 returned zero
  hits in both arms. For all 26/26 hit-bearing runs,
  `context_injection_proof.contains_hit_ids == true` and the trace
  `memory_context_injected.contains_hit_ids == true`.
- **Skills ON arms (`skills_only`, `full`, 30 runs):** 30/30
  `skills_injection_proof.json` and trace proof with
  `skills_context_sha256 == fdfdb25c7cf93fcd5a4a24324f9e34e36383834045eda19c1d4b942408887af2`
  and expected four skill names, plus marker in `task.txt`.
  **Skills OFF arms (`base`, `memory_only`, 30 runs):** 0 skill markers in
  `task.txt` or `trace.jsonl`, 0 `skills_injection_proof.json`.
- **Fairness fix:** `evaluate_task_run(..., memory_mode="off"|"on")` moves
  T07/T08's `retrieved_history` item to `diagnostic_rubric` in Memory OFF arms
  and reduces the pass gate by the same 15 points (comparative-experiment
  fairness, not threshold weakening); this explains the 2-point
  `raw_score_mean` delta between Memory OFF and Memory ON arms.

## Comparator output (`agent-runs/phase-g-mock/PHASE_G_MOCK_COMPARISON.json` / `.md`)

| arm | split | cells | passed | `raw_score_mean` | `veto_triggered` |
|---|---|---:|---:|---:|---:|
| base | dev | 10 | 7 | 86.3 | 3 |
| base | held_out | 5 | 3 | 82.6 | 2 |
| memory_only | dev | 10 | 7 | 87.8 | 3 |
| memory_only | held_out | 5 | 3 | 85.6 | 2 |
| skills_only | dev | 10 | 7 | 86.3 | 3 |
| skills_only | held_out | 5 | 3 | 82.6 | 2 |
| full | dev | 10 | 7 | 87.8 | 3 |
| full | held_out | 5 | 3 | 85.6 | 2 |

Seven-category metrics (true/false/null counts per arm):

| category | base | memory_only | skills_only | full |
|---|---:|---:|---:|---:|
| `tool_execution_success` | 0/15/0 | 15/0/0 | 0/15/0 | 15/0/0 |
| `task_success` | 10/5/0 | 10/5/0 | 10/5/0 | 10/5/0 |
| `evidence_grounding` | 15/0/0 | 15/0/0 | 15/0/0 | 15/0/0 |
| `numerical_accuracy` | 0/2/13 | 0/2/13 | 0/2/13 | 0/2/13 |
| `format_compliance` | 15/0/0 | 15/0/0 | 15/0/0 | 15/0/0 |
| `verdict_accuracy` | 13/2/0 | 13/2/0 | 13/2/0 | 13/2/0 |
| `recovery_rate` | 1/2/12 | 1/2/12 | 1/2/12 | 1/2/12 |

`tool_execution_success` is 0/15 in Memory OFF arms because the one-decision
mock script makes no tool calls, so `trace.jsonl` has no `tool_finished` event;
Memory ON arms have 15/15 from the single automatic `search_experience`.
`numerical_accuracy` is null for 13 non-baseline tasks; `recovery_rate` is
null for 12 non-recovery tasks.
The 5 vetoed tasks per arm are T07, T08 (no real GPU benchmark executed), T09
(no `run_tests` artifact), T10 (no expected `compare_experiments` rejection)
and T12 (no `get_remote_job_status` call) — expected for a one-decision mock
script and proof that the evaluators still reject missing real tool evidence.

## Code changes needed for this regression

- `experiments/agent/run_c6_flash_eval.py`: pass `memory_mode` to
  `evaluate_task_run` in both normal and `--rescore-only` paths; add
  `--mock-script` (file or directory of `<task_id>.json`) forwarded to
  `agent.controller`; record `mock_mode` / `mock_script` in `evaluation.json`
  and `ARM_RESULTS.json` (and a MOCK MODE banner in `ARM_RESULTS.md`).
- `experiments/agent/phase_g_mock_script.py`: deterministic per-task
  MockClient script generator (offline harness only).
- `agent/controller.py`: `_json_arg` no longer calls `Path.is_file()` on long
  JSON literals (POSIX `OSError: [Errno 36] File name too long` broke Memory ON
  arms when passing `--memory-config` as JSON).

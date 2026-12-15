# CODEBUDDY.md This file provides guidance to CodeBuddy Code when working with code in this repository.

## What this project is

An automated R&D Agent that modifies vLLM in an isolated environment and validates gains with independent tests and multi-workload experiments. The target is vLLM (only engine in Phase A). Python is the orchestration language; SQLite + JSONL hold tasks/experiments/traces; Docker + Git Worktree isolate agent code changes. Detailed scope and phase checklist live in `项目书.md`; reproducible results and commands live in `README.md` and `experiments/README.md`. Work proceeds strictly A→F; source-code modification of vLLM is reserved for Phase F, never in earlier phases.

Two execution contexts matter:
- **Windows host**: pure-logic development and unit tests only (no GPU, no vLLM).
- **WSL2 `RunHe` (local) / RTX 4090 server (primary)**: real vLLM 0.10.2 + CUDA GPU experiments. Model weights, `.venv` and `runs/` on the 4090 live under `~/experiments/inference-optimization-agent`.

Never fabricate GPU results. If GPU/CUDA/model is unavailable, mark findings as unverified on real hardware. All acceptance thresholds must be configurable, not hard-coded into any agent prompt. Do not describe a start-parameter/concurrency change as a source-level optimization. Correctness must pass before an optimization is marked successful.

## Commonly used commands

Pure logic (Windows, no dependencies required):
```powershell
python -m unittest -v
```

Local reproduction (WSL2 `RunHe`). First time installs `uv`; existing envs start at the `source` line. `smoke.json` points at local Qwen3-0.6B on the D drive; override with `--model`:
```bash
~/.local/bin/uv venv ~/.venvs/ioa --python /usr/bin/python3
~/.local/bin/uv pip install --python ~/.venvs/ioa/bin/python -r requirements.txt
source ~/.venvs/ioa/bin/activate
python bench.py --plan          # print the exact server/client argv without running
python bench.py                 # run the full warmup + N measured rounds
```

RTX 4090 server (BF16 Qwen3-8B). `smoke-4090.json` sets 85% GPU memory and 1024-token context; actual KV cache is reported in the server log:
```bash
source .venv/bin/activate
python3 fetch_qwen3_8b.py models/Qwen3-8B   # restore/verify weights from ModelScope (SHA-256 checked)
python3 bench.py --config smoke-4090.json
```

Compare two benchmark directories, or batch comparisons with paired uncertainty:
```bash
python compare.py runs/<baseline> runs/<candidate>
python3 performance_comparison.py --pair <base> <cand> [--independent-pairs] [--confidence 0.95]
```

Isolated tools (Linux Docker host). Each writes a task dir under `agent-runs/<taskID>/` containing `trace.jsonl`, tool JSON outputs, logs and `artifacts/`:
```bash
python3 agent_runtime.py --model-dir models/Qwen3-8B \
  --site-packages .venv/lib/python3.10/site-packages
python3 source_tools.py --repo <vllm repo> --revision <commit> --worktree <path> \
  --query <literal> [--reuse-worktree] [--path <file> --start N --count N]
python3 scheduler_tests.py --source-archive cache/source/scheduler-source.tar.gz \
  --site-packages .venv/lib/python3.10/site-packages \
  --fixture-cache cache/test-fixtures --suite core   # or: smoke
python3 run_correctness_baseline.py <output> [--pilot] [--serial]
python3 run_profiler.py <output> --input-len 128      # Nsight Systems trace + SQLite export
python profile_report.py capture.sqlite --output summary.json
```

Correctness collect/compare and fault injection:
```bash
python correctness.py collect --dataset experiments/correctness/cases.jsonl --output <dir> --model <model>
python correctness.py compare <baseline> <candidate> --max-logprob-delta <tol> [--max-token-mismatches N]
python correctness_faults.py <baseline> --max-logprob-delta <tol>
```

Dependencies: `requirements.txt` (vllm 0.10.2, transformers 4.55.4, numpy, pandas), `requirements-test.txt` (pytest + plugins), `requirements-wsl.lock` (full frozen WSL env). Docker uses the host's `python:3.10-slim` image. vLLM scheduler revision under test is pinned to `01efc7ef781391e744ed08c3292817a773d654e6`.

## Architecture / big picture

Every entry point is a standalone CLI script. They share `agent_runtime.py` for the `Trace` event log (Task/Plan/Inspect/Baseline/Test/Correctness/Profile/Evaluate/Report states) and for hardened Docker options. A trace is append-only JSONL; each tool records `tool_started`/`tool_finished` with inputs, duration, status, failure and cleanup errors.

Measurement core:
- `bench.py` freezes a seeded `vllm.benchmarks.datasets.RandomDataset` workload to `workload.jsonl` (SHA-256 in `manifest.json`), starts a private `vllm serve` (loopback only, eager, prefix caching off), runs `vllm bench serve` with `ignore-eos` for fixed output length, samples `nvidia-smi` telemetry every 500 ms, validates every round for completion and exact token lengths, then writes per-round JSON/CSV/log plus `median.json` under `runs/<UTCtimestamp>/`. Metrics: TTFT/TPOT/E2EL at P50/P95/P99 and request/output throughput. `--plan` prints argv; `--nvtx` wraps each round in a CUDA NVTX range for profiling.
- `compare.py` reports per-metric % change but refuses incompatible workloads/config/GPU/server/client — it does not infer correctness or significance.
- `performance_comparison.py` is the batch-level evaluator: multiple baseline/candidate pairs, direction-aware improvement, MAD/spread, and an order-statistic confidence interval only when independent pairs are declared and sufficient. It rejects reused raw measurements and version drift within an arm.

Agent tools (Phase B):
- `source_tools.py` pins a Git worktree to an exact commit and exposes `search_source`, `read_source`, `git_diff`. It blocks path traversal, symlinks, oversized/untracked files and caps result sizes. `--reuse-worktree` verifies the checkout belongs to the same repo and commit.
- `scheduler_tests.py` runs upstream `tests/v1/core/test_scheduler.py` (+ `test_async_scheduler.py` in `core`) from a pinned Git archive, importing Python source first while reusing the installed wheel's native extensions and generated `_version.py`. Smoke suite selects 17 cases; core runs all files. Results are parsed from JUnit XML.
- `correctness.py` collects per-request token IDs, text, finish/stop reasons and logprobs for a 100-case corpus (`correctness_dataset.py`: short/long/math/code/dialogue/shared_prefix/mixed/boundary) with fixed sampling, then compares two captures under configurable logprob/token tolerances. `correctness_faults.py` proves the comparator detects six injected faults (truncate, replace_token, lost_request, early_stop, logprob, swapped_outputs). `run_correctness_baseline.py` captures N rounds in containers.
- `run_profiler.py` wraps `bench.py` in `nsys profile --trace=cuda,nvtx`, exports SQLite; `profile_report.py` unions CUDA kernel intervals inside the single marked NVTX range and reports per-device/kernel activity.
- `fetch_qwen3_8b.py` downloads Qwen3-8B from ModelScope with resumable, SHA-256-verified files and shard discovery.

Results layout: `runs/` = raw benchmark dirs; `agent-runs/` = per-task traces and tool artifacts; `experiments/` = human-readable index, per-topic PLAN/CHECKLIST/RESULTS docs under `correctness/`, `profiling/`, `comparison/`, `agent/`, plus archived `records-*.zip` with `.sha256`. These three directories are gitignored (see `.gitignore`). `smoke.json` (local 0.6B) and `smoke-4090.json` (server 8B) are the default configs; CLI flags override `model`/`input_len`/`concurrency`.

Agent core (`agent/` package, run modules as `python -m agent.<name>` from the repo root): `tool_registry.py` unifies all 12 tools behind schema-validated dispatch (one JSON artifact + `tool_started`/`tool_finished` trace events per call; GPU tools declare `requires_posix` and are routed by `agent/execution/` — `SshExecutor` delegates them to an idempotent fixed worker on the GPU server, so a Windows-hosted agent runs real experiments with call_id dedup and structured errors). `state_machine.py` implements the 13-state optimization lifecycle; `safety_guard.py` holds all acceptance thresholds (`AcceptancePolicy`, calibrated per-metric regression tolerances from the A/A experiment) and blocks benchmarking after unit-test failure, refuses acceptance without passed correctness, and rolls back regressions beyond tolerance. `orchestrator.py` executes static JSON plans (`--plan <file>`); `controller.py` + `context_builder.py` + `decision_schema.py` implement the dynamic LLM mode (one structured decision per step, six actions, deterministic validation, dual budget in `budget.py`), with the decision model via `agent/llm/` (MockClient offline; OpenAI-compatible API, key only from the `LLM_API_KEY` env). Candidate evidence is isolated per attempt; `agent/memory/` provides the SQLite experience store, weighted retrieval, seed importer and evaluation. Example plans and LLM task files live in `experiments/agent/`. Tests: the `test_tool_*`/`test_state_machine`/`test_safety_guard`/`test_orchestrator`/`test_memory_*`/`test_execution`/`test_llm_client`/`test_controller` files at the repo root.

Conventions to preserve: fixed seed and frozen workload hash for reproducibility; strict validation that aborts and keeps raw records on any incomplete/anomalous round; latency-lower-is-better / throughput-higher-is-better; small samples (16 requests) are flow checks only and must not be claimed as performance wins. Check `项目书.md` checkbox state and `README.md` before claiming a phase complete, and update both plus `experiments/README.md` after each phase per the development requirements.

# Phase D Agent Skills

Phase D requires four executable Skills; each Skill has `SKILL.md`, an executable `run_skill.py` standalone CLI, an input/output `schema.json`, `example.json`, `example_output.json` generated from real archived data, and unittest coverage. Skills call the existing real tools and emit structured JSON, not natural-language advice.

## Planned layout

| Skill | Directory | Status |
| --- | --- | --- |
| 1. Inference Bottleneck Diagnosis | `skills/inference_bottleneck_diagnosis/` | Planned (other track) |
| 2. GPU Profiling Analysis | `skills/gpu_profiling_analysis/` | Planned (other track) |
| 3. Correctness Regression | `skills/correctness_regression/` | Implemented in this track |
| 4. Benchmark Result Interpretation | `skills/benchmark_result_interpretation/` | Implemented in this track |

Test modules: `skills/test_skills_a.py` (Skills 1 and 3 of the Phase D numbering above: Benchmark Result Interpretation + Correctness Regression, implemented here) and `skills/test_skills_b.py` (planned, other track). The other track's directories/tests are intentionally not described as completed here.

## Implemented skills

### `skills/benchmark_result_interpretation/`
Calls `compare.py` and `performance_comparison.py`, reads `evaluation/acceptance_policy_v2.json` (`v2-frozen-20261224`), applies direction-aware signed improvement, freezes A/A MAD noise bands (weekend `output_throughput` 0.064–0.126%, `p99_tpot_ms` 0.052–0.296%), refuses incompatible workloads/reused measurements, flags 16-request runs `FLOW_CHECK_ONLY_NOT_PERFORMANCE_CLAIM`, and never claims significance without independent pairs. `--self-test` uses real archived `runs/`.

```bash
source .venv/bin/activate
python3 skills/benchmark_result_interpretation/run_skill.py \
  --input skills/benchmark_result_interpretation/example.json
python3 skills/benchmark_result_interpretation/run_skill.py --self-test
```

### `skills/correctness_regression/`
Calls `correctness.py` (`collect` / `run_correctness` / `compare_records`) and `correctness_faults.py` (`inject`). Validates dataset SHA-256 and model identity before GPU collection, checks sample IDs, `token_ids`, `logprobs`, `finish_reason` against configurable tolerances, supports offline raw-capture and archived-report analysis, and verifies detection of all six injected faults. Never hardcodes `passed`.

```bash
source .venv/bin/activate
python3 skills/correctness_regression/run_skill.py \
  --input skills/correctness_regression/example.json --fault-injection-check
python3 skills/correctness_regression/run_skill.py --self-test
```

## Tests
Run on the GPU server (`chunge` under `~/experiments/inference-optimization-agent`):
```bash
source .venv/bin/activate
python3 -m unittest skills.test_skills_a -v
python3 -m unittest discover -q
```
`correctness_faults.py` at the repository root is required by the fault-injection check (operates in memory, does not modify captures). Windows host is for editing/scp/git only; no GPU or vLLM execution on Windows.

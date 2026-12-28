# Phase D Agent Skills

Four executable Skills. Each directory contains `SKILL.md`, an executable `run_skill.py` CLI, an input/output `schema.json`, `example.json` and `example_output.json` generated from real archived data, and unittest coverage. Skills call real tools and emit structured JSON, not natural-language advice.

| Skill | Directory | Tests |
| --- | --- | --- |
| Benchmark Result Interpretation | `skills/benchmark_result_interpretation/` | `skills/test_skills_a.py` |
| Correctness Regression | `skills/correctness_regression/` | `skills/test_skills_a.py` |
| GPU Profiling Analysis | `skills/gpu_profiling_analysis/` | `skills/test_skills_b.py` |
| Inference Bottleneck Diagnosis | `skills/inference_bottleneck_diagnosis/` | `skills/test_skills_b.py` |

## Usage

```bash
source .venv/bin/activate
python3 skills/benchmark_result_interpretation/run_skill.py --self-test
python3 skills/correctness_regression/run_skill.py \
  --input skills/correctness_regression/example.json --fault-injection-check
python3 skills/gpu_profiling_analysis/run_skill.py --self-test
python3 skills/inference_bottleneck_diagnosis/run_skill.py --input skills/inference_bottleneck_diagnosis/example.json
```

## Behaviour

- **Benchmark Result Interpretation**: calls `ioa/compare.py` and `ioa/performance_comparison.py`, reads frozen `evaluation/acceptance_policy_v2.json` (`v2-frozen-20261224`), applies direction-aware signed improvement and A/A MAD noise bands, refuses incompatible workloads or reused measurements, flags 16-request runs `FLOW_CHECK_ONLY_NOT_PERFORMANCE_CLAIM`, and never claims significance without independent pairs.
- **Correctness Regression**: calls `ioa/correctness.py` and `ioa/correctness_faults.py`, validates dataset SHA-256 and model identity before GPU collection, checks sample IDs, `token_ids`, `logprobs` and `finish_reason`, supports offline capture analysis and six-fault detection. Never hardcodes `passed`.
- **GPU Profiling Analysis**: calls `profile_report.summarize_profile()` (Nsight SQLite) or reads `microbench/profile_v2.py` CSV/validation outputs; separates cProfile overhead from formal measurement and flags attribution distortion; never claims speedup from hotspot percentage.
- **Inference Bottleneck Diagnosis**: consumes real profiling summaries, resolves source locations from the pinned archive, compares against `experiments/microbenchmark/scaling-model.json`, and ranks hypotheses with upper bounds, risks and verification plans; enforces "占比高 ≠ 可优化" and never prescribes an unmeasured code change as beneficial.

## Tests

Run on the GPU server (`chunge` under `~/experiments/inference-optimization-agent`):

```bash
python3 -m unittest skills.test_skills_a skills.test_skills_b -v
python3 -m unittest discover -q
```

Windows is for editing, sync and git only; no GPU or vLLM execution on Windows.

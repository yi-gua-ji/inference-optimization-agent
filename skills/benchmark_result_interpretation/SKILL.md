# Benchmark Result Interpretation (Phase D, Skill 4)

## Purpose
Turn raw benchmark run directories into a structured, direction-aware interpretation by calling the existing real comparison tools (`compare.py`, `performance_comparison.py`) and the frozen acceptance policy (`evaluation/acceptance_policy_v2.json`). It never synthesizes GPU results, never infers correctness, and never claims statistical significance without declared independent pairs.

## When to use
After `bench.py` produces two (or more) `runs/<UTCtimestamp>/` directories and you need to decide whether an observed change is a real gain, a soft/hard regression, or A/A noise — before feeding evidence into `evaluation/acceptance_engine.py`.

## Inputs
`example.json` validates against `schema.json` (`$defs.input`):

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `baseline`, `candidate` | string | — | Two run directories (relative to project root or absolute); alternative to `pairs` |
| `pairs` | array of `[baseline, candidate]` | — | Multiple matched pairs (mutually exclusive with `baseline`/`candidate`) |
| `policy_path` | string | `evaluation/acceptance_policy_v2.json` | Frozen policy providing thresholds and A/A noise bands |
| `independent_pairs` | bool | `false` | Declare that pairs were executed independently; required for any confidence interval |
| `confidence` | number in (0, 1) | `0.95` | Confidence level passed to `median_interval` |
| `min_samples_per_round` | integer >= 1 | `128` | Configurable minimum requests per round for sample adequacy |

Paths are resolved relative to the repository root (`~/experiments/inference-optimization-agent` on `chunge`), not the caller's CWD.

## Exact invocation
```bash
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
python3 skills/benchmark_result_interpretation/run_skill.py \
  --input skills/benchmark_result_interpretation/example.json \
  --output /tmp/interpretation.json
python3 skills/benchmark_result_interpretation/run_skill.py --self-test
```
`--self-test` reads real archived `runs/` data and `weekend/aa_weekend_summary.json` to check loading, flow-check flagging, noise-band classification, independent-pair refusal semantics and incompatible-pair refusal. It prints a structured report and exits non-zero if any structural check fails.

## Interpretation rules
1. **Real tools only.** `performance_comparison.compare_experiments` loads every run via `compare.load_measurements` and enforces identical frozen workload hash, config, GPU, server, client, torch, python, input tokens, no reused raw measurements, and no vLLM version drift within an arm. `compare.load_run` / `compare.compare` supply first-pair raw medians and raw percentage changes. Any `ValueError` becomes `status: INCOMPATIBLE_INPUT` with a machine-readable reason code.
2. **Direction-aware sign.** `signed_improvement_pct = (candidate - baseline)/baseline*100` for `higher_better_metrics` (`output_throughput`, `request_throughput`) and `(baseline - candidate)/baseline*100` for latency metrics; positive always means candidate better. `metric_deltas` also preserves raw change percentages and medians.
3. **Frozen A/A noise bands.** From `policy.aa_basis.weekend_e2e_aa`, the load matching `(input_len, concurrency)` gives `output_throughput_mad_pct` and `p99_tpot_ms_mad_pct` (frozen ranges 0.064–0.126% and 0.052–0.296%). `|signed_improvement_pct| <= 3 * MAD` is classified `within_noise_band`; otherwise `outside_noise_band`. Thresholds (`soft_regression_tolerance_pct`, `e2e_regression_tolerance_pct`, `min_e2e_gain_pct`) come from the policy file, not from code.
4. **Flow-check guard.** Runs with <= 16 requests/round are always flagged `FLOW_CHECK_ONLY_NOT_PERFORMANCE_CLAIM` in `reason_codes` and `warnings`, and `status` is `FLOW_CHECK_ONLY_NOT_PERFORMANCE_CLAIM`; deltas from such runs must not be claimed as performance wins. Runs above 16 but below `min_samples_per_round` yield `INSUFFICIENT_SAMPLES`.
5. **Significance guard.** Without `independent_pairs: true`, `significance.claimed` is always `false` (`NO_INDEPENDENT_PAIRS_FOR_SIGNIFICANCE`). With independent pairs, the order-statistic median interval from `median_interval` is reported; significance is claimed only if the interval excludes zero, and is explicitly marked as not a formal hypothesis test.
6. **Status precedence.** `INVALID_INPUT` / `INCOMPATIBLE_INPUT` > `FLOW_CHECK_ONLY_NOT_PERFORMANCE_CLAIM` > `INSUFFICIENT_SAMPLES` > `HARD_REGRESSION` > `SOFT_REGRESSION` > `PERFORMANCE_GAIN` > `WITHIN_NOISE_BAND` > `INCONCLUSIVE`.

## Outputs
`example_output.json` validates against `schema.json` (`$defs.output`). Required keys: `status`, `direction`, `metric_deltas`, `noise_band_check`, `significance`, `sample_adequacy`, `confidence`, `evidence_paths`, `warnings`, `reason_codes`; plus `pairs`, `policy_version`, `tool_attribution`.

## Examples
`example.json` uses real weekend A/A pair `runs/20261218T022755013365Z` vs `runs/20261218T022917137256Z` (128x1, 16 requests/round, 3 repeats). Its generated `example_output.json` reports the real per-metric deltas, within-band noise classification, `FLOW_CHECK_ONLY_NOT_PERFORMANCE_CLAIM`, and `significance.claimed: false`.

## Limitations
- Does not run vLLM or validate correctness; use `skills/correctness_regression/` for output equivalence.
- `performance_comparison.compare_experiments` rejects multi-arm batches when run configs differ on any field including `port`; use single-pair input or matched runs sharing full config.
- Order-statistic intervals are distribution-free but not a formal hypothesis test; with few pairs `interval_status` is `insufficient_pairs`.
- 16-request runs are flow checks by project convention regardless of `min_samples_per_round`.

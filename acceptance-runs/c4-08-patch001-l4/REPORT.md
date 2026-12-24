# C4-08 C1 (scheduler-patch-001) Formal Verdict

campaign: `acceptance-runs/c4-08-patch001-l4`
candidate identity: `3ed91983c3bf47784e527fd5fd04d8e2855f815a72b93213b054b8c3449b360a` (attempt 2)
generated: 2026-12-24T05:45:48Z

## 优化判定 (AcceptanceEngine optimization verdict)

**INCONCLUSIVE**

- decision_stage: `microbenchmark`
- reason_code: `STALE_OR_INVALID_EVIDENCE`
- reason_detail: Microbenchmark evidence identity/attempt/status is invalid
- engine: `evaluation.acceptance_engine.judge_with_reason` (result reproduced verbatim, never hand-forced)

## 回滚动作 (policy action, NOT an engine judgment)

- **DO_NOT_MERGE_KEEP_BASELINE**: Engine verdict INCONCLUSIVE did not meet the acceptance gates; keep the baseline and do not merge the candidate.
- `is_engine_judgment`: false; this action is derived from the optimization verdict `INCONCLUSIVE` by deployment policy.

## 证据消费 (engine-consumed evidence)

- consumed_evidence: candidate_identity, build, unit_tests, correctness
- missing_evidence: microbenchmark
- skipped_stages: e2e
- engine report verdict: `inconclusive`

### Parsed stage evidence

- L1 build identity: pass (checks: probe_vllm_available=True, probe_scheduler_sha256_match=True, probe_source_root_match=True, coordinator_sha256_match=True, source_identity_manifest_match=True, archive_pax_comment_match=True, archive_scheduler_sha256_match=True, archive_coordinator_sha256_match=True)
- L1 upstream tests: 46 passed / 0 failures / 0 errors (JUnit tests=46, testcase=46); targeted: 9 tests, ok=True
- L2 golden: 6 scenarios x 100 samples, valid=S1:100, S2:100, S3:100, S4:100, S5:100, S6:100, invalid=0, golden_passed=True
- L2 model output: 100 samples vs Ref1/Ref2/Ref3, all_passed=True, recollect_required=False, max_matched_logprob_delta=ref1:0.0, ref2:0.0, ref3:0.0
- L3 microbenchmark: `invalid` (explicitly downgraded, not skipped by hand; formal recollect_required=true)
- L4 e2e: 24/24 arms identity_ok, 12 pairs, loads=E1, E2, E3, E4

## 污染样本 (contaminated evidence)

- L3 c4-08-standard-20261222-151520 pair02 baseline-arm stall confirmed (S1 baseline 89452.5 ns vs pair01 72502.5 ns; S2 baseline 207839.0 ns vs pair01 157458.5 ns); 2-pair standard preset cannot serve as formal microbenchmark evidence; sign-mixed deltas not attributable to C1

## L4 方向性指标 (signed improvement: + better / - worse)

sign_convention: positive = candidate improvement, negative = candidate regression, after applying metric direction (higher_better / lower_better)
metric_directions: higher_better=output_throughput, request_throughput; lower_better=p50_e2el_ms, p50_tpot_ms, p50_ttft_ms, p95_e2el_ms, p95_tpot_ms, p95_ttft_ms, p99_e2el_ms, p99_tpot_ms, p99_ttft_ms

- best_improvement_pct (all aggregates + 12 pairs): +17.936% (E4 / 512x2-pair3 / p50_ttft_ms, direction=lower_better)
- worst_regression_pct (all aggregates + 12 pairs): -21.529% (E4 / 512x2-pair2 / p50_ttft_ms, direction=lower_better)
- best_improvement_pct_aggregate_only: +1.547% (E2 / aggregate / p99_ttft_ms)
- worst_regression_pct_aggregate_only: -1.099% (E1 / aggregate / p99_ttft_ms)
- best_improvement_pct / worst_regression_pct scan ALL 11 metrics across 4 aggregate rows AND 12 individual pairs; per-pair extremes include pair-level measurement noise, while the aggregate_only extremes are load-level medians
- L3 invalid evidence stops the engine at stage `microbenchmark`; L4 results below are parsed from real artifacts and recorded in combined_evidence.json, but are `skipped_stages` for the engine judgment.

### Per-load 11 signed metrics + per-pair values

- E1 (128x1, 3 pairs):
  - 11 metrics: output_throughput -0.070%, request_throughput -0.070%, p50_ttft_ms -0.274%, p95_ttft_ms -0.941%, p99_ttft_ms -1.099%, p50_tpot_ms -0.089%, p95_tpot_ms -0.201%, p99_tpot_ms -0.162%, p50_e2el_ms -0.067%, p95_e2el_ms -0.171%, p99_e2el_ms -0.146%
  - best_improvement_pct: +0.428% (128x1-pair2 / p50_ttft_ms); worst_regression_pct: -9.938% (128x1-pair3 / p99_tpot_ms); best_hard_improvement_pct: +0.113% (128x1-pair1 / p99_e2el_ms)
  - 128x1-pair1: output_throughput +0.043%, request_throughput +0.043%, p50_ttft_ms -0.274%, p95_ttft_ms -0.941%, p99_ttft_ms -1.099%, p50_tpot_ms +0.027%, p95_tpot_ms +0.142%, p99_tpot_ms +0.188%, p50_e2el_ms +0.053%, p95_e2el_ms +0.011%, p99_e2el_ms +0.113%
  - 128x1-pair2: output_throughput -0.070%, request_throughput -0.070%, p50_ttft_ms +0.428%, p95_ttft_ms +0.177%, p99_ttft_ms -0.053%, p50_tpot_ms -0.089%, p95_tpot_ms -0.201%, p99_tpot_ms -0.162%, p50_e2el_ms -0.067%, p95_e2el_ms -0.171%, p99_e2el_ms -0.146%
  - 128x1-pair3: output_throughput -3.181%, request_throughput -3.181%, p50_ttft_ms -2.446%, p95_ttft_ms -4.259%, p99_ttft_ms -4.196%, p50_tpot_ms -1.048%, p95_tpot_ms -8.828%, p99_tpot_ms -9.938%, p50_e2el_ms -0.987%, p95_e2el_ms -8.561%, p99_e2el_ms -9.640%
- E2 (128x2, 3 pairs):
  - 11 metrics: output_throughput +0.523%, request_throughput +0.523%, p50_ttft_ms +0.356%, p95_ttft_ms +1.075%, p99_ttft_ms +1.547%, p50_tpot_ms +0.700%, p95_tpot_ms +0.414%, p99_tpot_ms +0.394%, p50_e2el_ms +0.404%, p95_e2el_ms +0.641%, p99_e2el_ms +0.676%
  - best_improvement_pct: +5.427% (128x2-pair1 / p50_ttft_ms); worst_regression_pct: -0.134% (128x2-pair2 / p99_e2el_ms); best_hard_improvement_pct: +1.870% (128x2-pair3 / p99_ttft_ms)
  - 128x2-pair1: output_throughput +0.565%, request_throughput +0.565%, p50_ttft_ms +5.427%, p95_ttft_ms +1.176%, p99_ttft_ms +1.547%, p50_tpot_ms +0.874%, p95_tpot_ms +0.958%, p99_tpot_ms +1.018%, p50_e2el_ms +0.404%, p95_e2el_ms +0.910%, p99_e2el_ms +0.724%
  - 128x2-pair2: output_throughput +0.023%, request_throughput +0.023%, p50_ttft_ms -0.064%, p95_ttft_ms +0.202%, p99_ttft_ms +1.372%, p50_tpot_ms -0.079%, p95_tpot_ms +0.179%, p99_tpot_ms +0.178%, p50_e2el_ms +0.007%, p95_e2el_ms +0.228%, p99_e2el_ms -0.134%
  - 128x2-pair3: output_throughput +0.523%, request_throughput +0.523%, p50_ttft_ms +0.356%, p95_ttft_ms +1.075%, p99_ttft_ms +1.870%, p50_tpot_ms +0.700%, p95_tpot_ms +0.414%, p99_tpot_ms +0.394%, p50_e2el_ms +0.445%, p95_e2el_ms +0.641%, p99_e2el_ms +0.676%
- E3 (512x1, 3 pairs):
  - 11 metrics: output_throughput +0.012%, request_throughput +0.012%, p50_ttft_ms +0.001%, p95_ttft_ms +0.113%, p99_ttft_ms +0.183%, p50_tpot_ms +0.016%, p95_tpot_ms +0.105%, p99_tpot_ms +0.046%, p50_e2el_ms -0.018%, p95_e2el_ms +0.113%, p99_e2el_ms +0.150%
  - best_improvement_pct: +2.161% (512x1-pair2 / p99_ttft_ms); worst_regression_pct: -0.114% (512x1-pair3 / p95_ttft_ms); best_hard_improvement_pct: +2.161% (512x1-pair2 / p99_ttft_ms)
  - 512x1-pair1: output_throughput +0.012%, request_throughput +0.012%, p50_ttft_ms -0.029%, p95_ttft_ms +0.113%, p99_ttft_ms +0.104%, p50_tpot_ms +0.016%, p95_tpot_ms +0.008%, p99_tpot_ms +0.026%, p50_e2el_ms -0.018%, p95_e2el_ms +0.113%, p99_e2el_ms +0.150%
  - 512x1-pair2: output_throughput +0.566%, request_throughput +0.566%, p50_ttft_ms +1.057%, p95_ttft_ms +1.084%, p99_ttft_ms +2.161%, p50_tpot_ms +0.588%, p95_tpot_ms +0.651%, p99_tpot_ms +0.570%, p50_e2el_ms +0.574%, p95_e2el_ms +0.707%, p99_e2el_ms +0.924%
  - 512x1-pair3: output_throughput +0.003%, request_throughput +0.003%, p50_ttft_ms +0.001%, p95_ttft_ms -0.114%, p99_ttft_ms +0.183%, p50_tpot_ms -0.040%, p95_tpot_ms +0.105%, p99_tpot_ms +0.046%, p50_e2el_ms -0.048%, p95_e2el_ms +0.002%, p99_e2el_ms +0.045%
- E4 (512x2, 3 pairs):
  - 11 metrics: output_throughput +0.132%, request_throughput +0.132%, p50_ttft_ms -0.414%, p95_ttft_ms +0.319%, p99_ttft_ms +0.620%, p50_tpot_ms -0.106%, p95_tpot_ms +0.005%, p99_tpot_ms +0.138%, p50_e2el_ms +0.009%, p95_e2el_ms +0.031%, p99_e2el_ms +0.320%
  - best_improvement_pct: +17.936% (512x2-pair3 / p50_ttft_ms); worst_regression_pct: -21.529% (512x2-pair2 / p50_ttft_ms); best_hard_improvement_pct: +0.911% (512x2-pair2 / p99_ttft_ms)
  - 512x2-pair1: output_throughput -0.039%, request_throughput -0.039%, p50_ttft_ms -0.414%, p95_ttft_ms +0.031%, p99_ttft_ms +0.330%, p50_tpot_ms -0.106%, p95_tpot_ms -0.031%, p99_tpot_ms -0.095%, p50_e2el_ms -0.019%, p95_e2el_ms -0.034%, p99_e2el_ms +0.068%
  - 512x2-pair2: output_throughput +0.132%, request_throughput +0.132%, p50_ttft_ms -21.529%, p95_ttft_ms +0.440%, p99_ttft_ms +0.911%, p50_tpot_ms +2.494%, p95_tpot_ms +0.005%, p99_tpot_ms +0.138%, p50_e2el_ms +0.009%, p95_e2el_ms +0.031%, p99_e2el_ms +0.320%
  - 512x2-pair3: output_throughput +0.239%, request_throughput +0.239%, p50_ttft_ms +17.936%, p95_ttft_ms +0.319%, p99_ttft_ms +0.620%, p50_tpot_ms -2.239%, p95_tpot_ms +0.287%, p99_tpot_ms +0.237%, p50_e2el_ms +0.284%, p95_e2el_ms +0.273%, p99_e2el_ms +0.397%


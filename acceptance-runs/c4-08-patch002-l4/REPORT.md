# C4-08 D1 (scheduler-patch-002) Formal Verdict

campaign: `acceptance-runs/c4-08-patch002-l4`
candidate identity: `ff4e9ff6fdc552e8826066c65d72329ce48bfcad39cd31d5ab2bd89915dc7233` (attempt 1)
generated: 2026-12-24T09:34:47Z

## 优化判定 (AcceptanceEngine optimization verdict)

**INCONCLUSIVE**

- decision_stage: `final_aggregation`
- reason_code: `NO_E2E_GAIN`
- reason_detail: No E2E gain (best hard delta -0.207% < 5.000%) and no microbenchmark win
- engine: `evaluation.acceptance_engine.judge_with_reason` (result reproduced verbatim, never hand-forced)

## 回滚动作 (policy action, NOT an engine judgment)

- **DO_NOT_MERGE_KEEP_BASELINE**: Engine verdict INCONCLUSIVE did not meet the acceptance gates; keep the baseline and do not merge the candidate.
- `is_engine_judgment`: false; this action is derived from the optimization verdict `INCONCLUSIVE` by deployment policy.

## 证据消费 (engine-consumed evidence)

- consumed_evidence: candidate_identity, build, unit_tests, correctness, microbenchmark, e2e
- missing_evidence: none
- skipped_stages: none
- engine report verdict: `inconclusive`
- registered_scenarios (policy): S1, S2, S3, S4, S5, S6; supplementary scenarios preserved in combined_evidence.json and in the L3 table below: S7-D, S8-M

### Parsed stage evidence

- L1 build identity: pass (checks: source_identity_manifest_match=True, source_identity_attempt_match=True, source_root_match=True, source_identity_scheduler_sha256_match=True, source_identity_kv_cache_manager_sha256_match=True, pinned_source_unmodified=True, on_disk_scheduler_sha256_match=True, on_disk_kv_cache_manager_sha256_match=True, archive_pax_comment_match=True, archive_scheduler_sha256_match=True, archive_kv_cache_manager_sha256_match=True, archive_source_root_match=True)
- L1 upstream tests: 46 passed / 0 failures / 0 errors (JUnit tests=46, testcase=46); targeted: 6/6 tests, ok=True
- L2 golden: 8 scenarios x 100 samples, valid=S1:100, S2:100, S3:100, S4:100, S5:100, S6:100, S7-D:100, S8-M:100, invalid=0, golden_passed=True
- L2 model output: 100 samples vs Ref1/Ref2/Ref3, all_passed=True, recollect_required=False, max_matched_logprob_delta=ref1:0.0, ref2:0.0, ref3:0.0
- L3 microbenchmark: `succeeded` (preset=formal, 2 AB/BA pairs, 500 samples, off_timed, CPU8 serial=True, workload_table_sha256=4f1e23e359083fe0, all_batches_golden_valid=True, contaminated=False)
- L4 e2e: 24/24 arms identity_ok, 12 pairs, loads=E1, E2, E3, E4

## 污染样本 (contaminated evidence / anti-contamination)

- contaminated_samples: none (all real-artifact checks below passed; L3 PAIRED evidence was not downgraded).

### Anti-contamination checks (artifact-derived)

- L1 build identity: 12/12 checks passed (scheduler=f3feed259ae0, kv_cache_manager=dad00792482b)
- L1 unit tests: 46 upstream pytest passed (JUnit 46 testcases, 0 failures/errors), targeted 6/6 OK
- L2 golden: 8 scenarios x 100 valid samples, 0 invalid, all reference_sha256 match
- L2 model output: 100 samples vs Ref1/Ref2/Ref3, 0 token mismatches, max_matched_logprob_delta=0.0, collector identity compatible
- L3 formal paired evidence clean: 2 AB/BA pairs x 500 samples, off_timed, CPU8 serial, workload_fp=4f1e23e359083fe0, A/A calibrated (S7-D/S8-M), baseline-arm stall not detected
- L4 e2e: 24/24 arms identity_ok (scheduler + kv_cache_manager), 12 pairs, 4 loads

## 方向性指标 (L4 signed improvement: + better / - worse)

sign_convention: positive = candidate improvement, negative = candidate regression, after applying metric direction (higher_better / lower_better)
metric_directions: higher_better=output_throughput, request_throughput; lower_better=p50_e2el_ms, p50_tpot_ms, p50_ttft_ms, p95_e2el_ms, p95_tpot_ms, p95_ttft_ms, p99_e2el_ms, p99_tpot_ms, p99_ttft_ms

- best_improvement_pct (all aggregates + 12 pairs): +18.086% (E4 / 512x2-pair2 / p50_ttft_ms, direction=lower_better)
- worst_regression_pct (all aggregates + 12 pairs): -20.530% (E4 / 512x2-pair3 / p50_ttft_ms, direction=lower_better)
- best_improvement_pct_aggregate_only: +3.313% (E2 / aggregate / p50_ttft_ms, direction=lower_better)
- worst_regression_pct_aggregate_only: -1.368% (E2 / aggregate / p95_ttft_ms, direction=lower_better)
- best_improvement_pct / worst_regression_pct scan ALL 11 metrics across 4 aggregate rows AND 12 individual pairs; per-pair extremes include pair-level measurement noise, while the aggregate_only extremes are load-level medians
- policy min_e2e_gain_pct=5.000%, hard_regression_metrics=output_throughput, p99_e2el_ms, p99_ttft_ms, e2e_regression_tolerance_pct=5.000%
- engine decision_stage=`final_aggregation`, consumed_evidence=candidate_identity, build, unit_tests, correctness, microbenchmark, e2e

### Per-load 11 signed metrics + per-pair values

- E1 (128x1, 3 pairs):
  - 11 metrics: output_throughput +0.026%, request_throughput +0.026%, p50_ttft_ms +0.131%, p95_ttft_ms +0.565%, p99_ttft_ms +0.835%, p50_tpot_ms -0.040%, p95_tpot_ms +0.067%, p99_tpot_ms +0.210%, p50_e2el_ms -0.015%, p95_e2el_ms +0.152%, p99_e2el_ms +0.224%
  - best_improvement_pct: +1.359% (E1 / 128x1-pair2 / p99_ttft_ms, direction=lower_better); worst_regression_pct: -0.351% (E1 / 128x1-pair3 / p99_ttft_ms, direction=lower_better); best_hard_improvement_pct: +1.359% (E1 / 128x1-pair2 / p99_ttft_ms, direction=lower_better)
  - 128x1-pair1: output_throughput +0.026%, request_throughput +0.026%, p50_ttft_ms +0.091%, p95_ttft_ms +0.565%, p99_ttft_ms +0.835%, p50_tpot_ms -0.069%, p95_tpot_ms +0.361%, p99_tpot_ms +0.452%, p50_e2el_ms -0.015%, p95_e2el_ms +0.305%, p99_e2el_ms +0.398%
  - 128x1-pair2: output_throughput +0.232%, request_throughput +0.232%, p50_ttft_ms +0.643%, p95_ttft_ms +1.275%, p99_ttft_ms +1.359%, p50_tpot_ms +0.240%, p95_tpot_ms +0.067%, p99_tpot_ms +0.210%, p50_e2el_ms +0.238%, p95_e2el_ms +0.152%, p99_e2el_ms +0.224%
  - 128x1-pair3: output_throughput -0.056%, request_throughput -0.056%, p50_ttft_ms +0.131%, p95_ttft_ms -0.025%, p99_ttft_ms -0.351%, p50_tpot_ms -0.040%, p95_tpot_ms -0.094%, p99_tpot_ms -0.131%, p50_e2el_ms -0.033%, p95_e2el_ms -0.144%, p99_e2el_ms -0.159%
- E2 (128x2, 3 pairs):
  - 11 metrics: output_throughput -1.133%, request_throughput -1.133%, p50_ttft_ms +3.313%, p95_ttft_ms -1.368%, p99_ttft_ms +0.287%, p50_tpot_ms -0.856%, p95_tpot_ms -1.058%, p99_tpot_ms -0.957%, p50_e2el_ms -0.969%, p95_e2el_ms -1.099%, p99_e2el_ms -1.011%
  - best_improvement_pct: +5.795% (E2 / 128x2-pair2 / p50_ttft_ms, direction=lower_better); worst_regression_pct: -1.881% (E2 / 128x2-pair1 / p99_ttft_ms, direction=lower_better); best_hard_improvement_pct: +2.232% (E2 / 128x2-pair2 / p99_ttft_ms, direction=lower_better)
  - 128x2-pair1: output_throughput -1.133%, request_throughput -1.133%, p50_ttft_ms -1.608%, p95_ttft_ms -1.708%, p99_ttft_ms -1.881%, p50_tpot_ms -0.856%, p95_tpot_ms -1.058%, p99_tpot_ms -0.957%, p50_e2el_ms -0.969%, p95_e2el_ms -1.099%, p99_e2el_ms -1.011%
  - 128x2-pair2: output_throughput +0.234%, request_throughput +0.234%, p50_ttft_ms +5.795%, p95_ttft_ms +1.207%, p99_ttft_ms +2.232%, p50_tpot_ms +0.140%, p95_tpot_ms +0.306%, p99_tpot_ms +0.159%, p50_e2el_ms +0.183%, p95_e2el_ms +0.234%, p99_e2el_ms +0.518%
  - 128x2-pair3: output_throughput -1.305%, request_throughput -1.305%, p50_ttft_ms +3.313%, p95_ttft_ms -1.368%, p99_ttft_ms +0.287%, p50_tpot_ms -1.300%, p95_tpot_ms -1.360%, p99_tpot_ms -1.374%, p50_e2el_ms -1.288%, p95_e2el_ms -1.393%, p99_e2el_ms -1.427%
- E3 (512x1, 3 pairs):
  - 11 metrics: output_throughput -0.031%, request_throughput -0.031%, p50_ttft_ms -0.129%, p95_ttft_ms -0.342%, p99_ttft_ms -0.207%, p50_tpot_ms -0.015%, p95_tpot_ms +0.093%, p99_tpot_ms +0.055%, p50_e2el_ms +0.011%, p95_e2el_ms +0.018%, p99_e2el_ms -0.015%
  - best_improvement_pct: +0.369% (E3 / 512x1-pair2 / p50_ttft_ms, direction=lower_better); worst_regression_pct: -1.183% (E3 / 512x1-pair1 / p99_ttft_ms, direction=lower_better); best_hard_improvement_pct: +0.146% (E3 / 512x1-pair3 / output_throughput, direction=higher_better)
  - 512x1-pair1: output_throughput -0.522%, request_throughput -0.522%, p50_ttft_ms -0.688%, p95_ttft_ms -1.145%, p99_ttft_ms -1.183%, p50_tpot_ms -0.331%, p95_tpot_ms -0.626%, p99_tpot_ms -1.073%, p50_e2el_ms -0.446%, p95_e2el_ms -0.787%, p99_e2el_ms -1.114%
  - 512x1-pair2: output_throughput -0.031%, request_throughput -0.031%, p50_ttft_ms +0.369%, p95_ttft_ms +0.205%, p99_ttft_ms +0.132%, p50_tpot_ms -0.015%, p95_tpot_ms +0.093%, p99_tpot_ms +0.055%, p50_e2el_ms +0.011%, p95_e2el_ms +0.018%, p99_e2el_ms -0.015%
  - 512x1-pair3: output_throughput +0.146%, request_throughput +0.146%, p50_ttft_ms -0.129%, p95_ttft_ms -0.342%, p99_ttft_ms -0.207%, p50_tpot_ms +0.202%, p95_tpot_ms +0.211%, p99_tpot_ms +0.170%, p50_e2el_ms +0.201%, p95_e2el_ms +0.177%, p99_e2el_ms +0.129%
- E4 (512x2, 3 pairs):
  - 11 metrics: output_throughput +0.060%, request_throughput +0.060%, p50_ttft_ms +0.860%, p95_ttft_ms +0.667%, p99_ttft_ms -0.088%, p50_tpot_ms +2.387%, p95_tpot_ms +0.051%, p99_tpot_ms -0.057%, p50_e2el_ms +0.184%, p95_e2el_ms +0.105%, p99_e2el_ms +0.024%
  - best_improvement_pct: +18.086% (E4 / 512x2-pair2 / p50_ttft_ms, direction=lower_better); worst_regression_pct: -20.530% (E4 / 512x2-pair3 / p50_ttft_ms, direction=lower_better); best_hard_improvement_pct: +4.458% (E4 / 512x2-pair2 / p99_e2el_ms, direction=lower_better)
  - 512x2-pair1: output_throughput -0.076%, request_throughput -0.076%, p50_ttft_ms +0.860%, p95_ttft_ms +0.667%, p99_ttft_ms -0.088%, p50_tpot_ms -0.244%, p95_tpot_ms -0.191%, p99_tpot_ms -0.173%, p50_e2el_ms -0.066%, p95_e2el_ms -0.332%, p99_e2el_ms +0.024%
  - 512x2-pair2: output_throughput +2.212%, request_throughput +2.212%, p50_ttft_ms +18.086%, p95_ttft_ms +0.837%, p99_ttft_ms +0.181%, p50_tpot_ms +2.387%, p95_tpot_ms +4.452%, p99_tpot_ms +5.669%, p50_e2el_ms +1.296%, p95_e2el_ms +4.918%, p99_e2el_ms +4.458%
  - 512x2-pair3: output_throughput +0.060%, request_throughput +0.060%, p50_ttft_ms -20.530%, p95_ttft_ms -0.126%, p99_ttft_ms -0.601%, p50_tpot_ms +2.595%, p95_tpot_ms +0.051%, p99_tpot_ms -0.057%, p50_e2el_ms +0.184%, p95_e2el_ms +0.105%, p99_e2el_ms -0.162%

## L3 逐场景改善率 (AB/BA paired median, + better)

preset=formal, 2 pairs, 500 samples/scenario, off_timed, CPU8 serial; A/A calibration on S7-D/S8-M = S7-D median +0.126% (MAD 0.083%, max_abs_swing 1.584%, 5 pairs), S8-M median +0.335% (MAD 0.570%, max_abs_swing 1.302%, 5 pairs)

| scenario | improvement_pct | pair_improvements | MAD% | A/A max_abs_swing% | local_status | role |
| --- | ---: | --- | ---: | ---: | --- | --- |
| S1 | -4.305% | +1.483, -10.093 | 5.788 | n/a | NO_GAIN | registered (engine-consumed) |
| S2 | -0.311% | +0.785, -1.408 | 1.097 | n/a | NO_GAIN | registered (engine-consumed) |
| S3 | +0.609% | +2.270, -1.053 | 1.661 | n/a | NO_GAIN | registered (engine-consumed) |
| S4 | +1.188% | +2.835, -0.459 | 1.647 | n/a | NO_GAIN | registered (engine-consumed) |
| S5 | +0.921% | +2.176, -0.334 | 1.255 | n/a | NO_GAIN | registered (engine-consumed) |
| S6 | +1.113% | +1.403, +0.824 | 0.29 | n/a | NO_GAIN | registered (engine-consumed) |
| S7-D | +7.999% | +8.126, +7.872 | 0.127 | 1.584 | SUCCESS | supplementary (preserved, not registered) |
| S8-M | +3.510% | +4.616, +2.404 | 1.106 | 1.302 | SUCCESS | supplementary (preserved, not registered) |


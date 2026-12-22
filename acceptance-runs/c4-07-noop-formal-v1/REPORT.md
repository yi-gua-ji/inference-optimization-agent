# C4-07.5 P0-4 Formal noop Acceptance Report

campaign: `acceptance-runs/c4-07-noop-formal-v1`
candidate identity: `64410645cbd9099a9792ee113605eb237c5d49e776aa83f321b9c006c29427b2` (attempt 3, noop workspace candidate-workspaces/noop/attempt-0003)
generated: 2026-12-22T05:37:29Z

## verdict

**INCONCLUSIVE**

- decision_stage: microbenchmark
- reason_code: EXECUTION_FAILED
- reason_detail: Microbenchmark stage executed and failed
- consumed_evidence: candidate_identity, build, unit_tests, correctness, microbenchmark
- missing_evidence: 
- skipped_stages: e2e

The verdict above is the direct output of evaluation.acceptance_engine.judge_with_reason(); it was NOT forced to INCONCLUSIVE by hand.

## Stage execution, candidate identity and evidence consumed

- L1_build_probe: executed=True, pass=True, candidate_identity=64410645cbd9099a...
- L1_upstream_46_tests: executed=True, pass=True, candidate_identity=64410645cbd9099a...
- L2_golden: executed=True, pass=True, candidate_identity=64410645cbd9099a...
- L2_model: executed=True, pass=True, candidate_identity=64410645cbd9099a...
- L3_formal: executed=False, pass=False, candidate_identity=64410645cbd9099a...
- L4_e2e: executed=True, pass=True, candidate_identity=64410645cbd9099a...

Actual judge-consumed evidence stages: candidate_identity, build, unit_tests, correctness, microbenchmark.

## Unconsumed evidence and why

- `acceptance-runs/c4-07-noop/* (old campaign)`: historical, explicitly not overwritten/consumed
- `cache/source/scheduler-source.tar.gz`: old cached archive deliberately NOT used for L1
- `acceptance-runs/weekend-20261218/correctness/ref-1/2/3`: consumed indirectly via L2-Model compare reports
- `preflight.json`: informational machine state, not an acceptance level
- `l3-pilot/*`: anomaly gate only; not a formal L3 measurement
- `experiments/microbenchmark/campaigns/c4-07-noop-*`: old campaign L3, not consumed by this new campaign

## L3 per-scenario improvement (formal, 5 AB/BA pairs)

- S1: -0.751% (pairs=5, baseline median=68551.0 ns, candidate median=68921.5 ns, pair values=[4.119, -3.015, -2.322, -0.367, -0.751])
- S2: -0.915% (pairs=5, baseline median=152500.5 ns, candidate median=153687.0 ns, pair values=[2.182, -2.622, -1.788, -0.915, -0.915])
- S3: -0.741% (pairs=5, baseline median=404541.5 ns, candidate median=405490.0 ns, pair values=[0.696, -0.741, -0.91, -0.306, -1.118])
- S4: -0.488% (pairs=5, baseline median=746719.5 ns, candidate median=742247.0 ns, pair values=[0.645, 0.237, -0.875, -0.488, -0.579])
- S5: -0.722% (pairs=5, baseline median=755949.0 ns, candidate median=761407.5 ns, pair values=[0.124, -0.043, -0.722, -0.856, -0.746])
- S6: -0.167% (pairs=5, baseline median=317221.5 ns, candidate median=316250.5 ns, pair values=[1.22, 0.492, -0.167, -1.098, -0.597])

## L4 per-load improvement (4 loads x 3 pairs x 2 arms)

- E1 (128x1): output_throughput +0.023%, p50_e2el_ms +0.011%, p50_tpot_ms +0.037%, p50_ttft_ms -0.041%, p95_e2el_ms +0.006%, p95_tpot_ms -0.026%, p95_ttft_ms -0.132%, p99_e2el_ms -0.019%, p99_tpot_ms +0.036%, p99_ttft_ms -0.240%, request_throughput +0.023%
- E2 (128x2): output_throughput +0.046%, p50_e2el_ms +0.010%, p50_tpot_ms +0.207%, p50_ttft_ms -0.053%, p95_e2el_ms +0.052%, p95_tpot_ms +0.253%, p95_ttft_ms -0.252%, p99_e2el_ms -0.067%, p99_tpot_ms +0.299%, p99_ttft_ms -0.553%, request_throughput +0.046%
- E3 (512x1): output_throughput -0.017%, p50_e2el_ms -0.007%, p50_tpot_ms -0.046%, p50_ttft_ms -0.328%, p95_e2el_ms +0.014%, p95_tpot_ms -0.241%, p95_ttft_ms +0.824%, p99_e2el_ms +0.047%, p99_tpot_ms -0.214%, p99_ttft_ms +0.868%, request_throughput -0.017%
- E4 (512x2): output_throughput -0.160%, p50_e2el_ms -0.296%, p50_tpot_ms -3.144%, p50_ttft_ms +17.022%, p95_e2el_ms -0.287%, p95_tpot_ms -0.225%, p95_ttft_ms -0.163%, p99_e2el_ms -0.224%, p99_tpot_ms -0.459%, p99_ttft_ms +0.253%, request_throughput -0.160%

## Evidence gaps / contaminated samples

- L3 formal microbenchmark not fully executed

## Abnormally large gain analysis

- none: no >20%% improvement was observed on L3/L4, consistent with a no-semantic noop candidate.

## Interpretation

Verdict `INCONCLUSIVE` at stage `microbenchmark` (reason `EXECUTION_FAILED`).

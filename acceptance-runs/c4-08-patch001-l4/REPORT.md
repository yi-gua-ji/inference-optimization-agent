# C4-08 C1 (scheduler-patch-001) Formal Verdict

**decision: ROLLBACK_NO_GAIN** (stage=final_aggregation, reason=NO_E2E_GAIN)

24/24 L4 arms identity_ok (scheduler caafaae5 + kv_cache_coordinator 702ceb15 on ap arms); best hard-metric delta 1.547% (E2 p99_ttft_ms) and best output_throughput 0.523% (E2) are far below the 5% acceptance threshold and within A/A noise. L3 standard 2-pair results are contaminated by a pair02 baseline-arm stall (S1 baseline 89452ns vs 72502ns in pair01) and show sign-mixed +-5..19% values that cannot be attributed to this <2%-ceiling patch. Smoke pairs within noise. No correctness failure (9 targeted tests, 46 upstream tests, L2 Golden S1-S6 x100 0 invalid). Accept criterion not met; rollback candidate, keep all evidence.

## L4 per-load improvement (3 pairs each, 24/24 identity_ok)

- E1: output_throughput -0.070%, best hard delta 1.099%
- E2: output_throughput +0.523%, best hard delta 1.547%
- E3: output_throughput +0.012%, best hard delta 0.183%
- E4: output_throughput +0.132%, best hard delta 0.620%

## Evidence
- consumed: candidate_identity, build, unit_tests, correctness, microbenchmark, e2e
- missing: none; skipped: none
- L3 contamination: pair02 baseline arm stall, preserved

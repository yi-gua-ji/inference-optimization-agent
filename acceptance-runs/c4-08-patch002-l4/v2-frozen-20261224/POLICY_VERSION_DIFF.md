# D1 Policy / Calibration Version Diff (F-04.5 part 3b + part 4)

Versioned review directory: `acceptance-runs/c4-08-patch002-l4/v2-frozen-20261224/`
Original (verbatim, untouched): `acceptance-runs/c4-08-patch002-l4/{verdict.json,combined_evidence.json,REPORT.md}`

## Old vs new versions

| Item | Old (original D1 verdict) | New (versioned D1 review) |
| --- | --- | --- |
| Calibration | `experiments/microbenchmark/calibration.json`: 6 scenarios S1-S6 only; no S7-D/S8-M entries | Same file, 8 scenarios: S1-S6 unchanged + `S7-D` 4.266 / `S8-M` 3.175; added `confirmation_basis` and `exploratory_reference_only` |
| Policy | `evaluation/acceptance_policy_v2.json`, `policy_version="v2-frozen-20261224"`, `registered_scenarios=["S1".."S6"]`, no `registration_revision`, no `aa_basis.s7_s8_confirmation`; old `verdict.json` has no `policy_version`/`policy_soft_regression_tolerance_pct` fields | `policy_version="v2-frozen-20261224"` (frozen thresholds unchanged) + `registration_revision="v2-frozen-20261224+confirm-s7s8-registered"`; `registered_scenarios` adds `"S7-D"`, `"S8-M"`; added `aa_basis.s7_s8_confirmation` and `registration_scope`; old `aa_basis.s7_s8_aa_noise` marked `exploratory_reference_only: true` with its numbers unchanged |
| L3 A/A evidence | `aa_noise.json`: 5 AB/BA pairs, exploratory (`S7-D` MAD 0.083 / max_abs_swing 1.584; `S8-M` MAD 0.570 / max_abs_swing 1.302) | `aa_noise_v2.json`: 10 AB/BA pairs from confirmation campaign `f04-5-confirm-s7d-s8m-20261224T094910Z-1943199`, `experiment_class="confirmation"` (`S7-D` median +0.758, MAD 0.603, max_abs_swing 4.266, bootstrap CI [0.118, 2.108]; `S8-M` median +0.778, MAD 0.928, max_abs_swing 3.175, bootstrap CI [-0.545, 1.627]); exploratory data not merged |
| L3 A/B evidence | `ab-patch002` (2 AB/BA pairs) + `ab_summary.json`; S7-D/S8-M only in `supplementary_results`, not engine-consumed | `ab-patch002-v2` (3 AB/BA pairs) + `ab_summary_v2.json`; all 8 scenarios in engine-consumed `microbenchmark.results` (supplementary and all-scenario tables retained) |
| L4 main metric | Arm-median ratio (before F-04.5 L4 per-pair median口径) | Per-load median of the 3 signed per-pair improvement percentages, worst case = min across loads; raw arm medians preserved for independent recomputation |

## What changed

1. **L4 per-pair median main metric**: `l4_pair_statistics.main_metric` in `evaluation/acceptance_policy_v2.json` and `METRIC_SEMANTICS` in `evaluation/acceptance_evidence_contract.py` judge each load by the median of the 3 signed per-pair improvements (direction applied first), with `baseline_medians` / `candidate_medians` retained unmodified and never ratioed into the verdict metric.
2. **Soft tolerance bands**: frozen A/A-derived `soft_regression_tolerance_pct` (`output_throughput: 1.0`, `p50_tpot_ms: 1.0`) distinguishing normal A/A noise (inside tolerance, no `PERFORMANCE_TRADEOFF`) from a real soft regression (between tolerance and hard regression) and hard regression (at or beyond 5.0%). Derived solely from A/A calibration and weekend A/A noise before the D1 formal re-evaluation.
3. **Scenario registration**: S7-D and S8-M registered into `calibration.json` (`regression_tolerance_pct` / `min_improvement_pct` = 4.266 / 3.175) and `acceptance_policy_v2.json` (`registered_scenarios`), based ONLY on independent confirmation A/A data (`registration_scope`; `experiment_class="confirmation"`, 10 pairs, exploratory 5-pair `aa_noise.json` kept as `exploratory_reference_only`). `build_d1_verdict.py` separates (a) `aa_calibration_valid` — A/A calibration with >=3 pairs, finite median/MAD/max_abs_swing and valid L3 metadata, required for `l3_ok` — from (b) `supplementary_gain_claims`, where a "win" requires median > registered `noise_band_pct` AND positive pair fraction >= 0.8, otherwise explicitly `"within_noise_band"`. Versioned claims: `S7-D` median +5.925% > 4.266%, positive fraction 1.0 -> `win`; `S8-M` median +2.422% <= 3.175%, positive fraction 1.0 -> `within_noise_band` (no gain claim).

## What did NOT change

- Hard regression tolerance `e2e_regression_tolerance_pct = 5.0` on `hard_regression_metrics = ["p99_ttft_ms", "p99_e2el_ms", "output_throughput"]`.
- `min_e2e_gain_pct = 5.0`.
- Frozen soft tolerances (`output_throughput: 1.0`, `p50_tpot_ms: 1.0`); no threshold was tuned to a D1 verdict.
- L4 evidence: 24 raw arms (3 independent `(a, ap)` pairs x 4 loads x 2 variants), 12 pair deltas, identity/workload validation, exact 3-pair contract, anti-contamination checks.
- `build_d1_verdict.py` gates: exact 3 independent AB/BA pairs check, `validate_l3_metadata()`, paired median consistency, anti-contamination baseline-arm stall check, and full `judge_with_reason()` computation with zero hardcoded verdict/evidence fields.

## Original verdict vs versioned verdict (verbatim engine output)

### Original — `acceptance-runs/c4-08-patch002-l4/verdict.json`
- `optimization_verdict`: `INCONCLUSIVE`
- `decision_stage`: `final_aggregation`
- `reason_code`: `NO_E2E_GAIN`
- `reason_detail`: `No E2E gain (best hard delta -0.207% < 5.000%) and no microbenchmark win`

### Versioned — `acceptance-runs/c4-08-patch002-l4/v2-frozen-20261224/verdict.json`
- `optimization_verdict`: `PERFORMANCE_TRADEOFF`
- `decision_stage`: `final_aggregation`
- `reason_code`: `SOFT_REGRESSION`
- `reason_detail`: `Soft regressions ['output_throughput'] without sufficient hard gain; soft_noise_within_tolerance=['p50_tpot_ms']`

Both verdicts are exact outputs of `evaluation.acceptance_engine.judge_with_reason()`; no outcome was predicted or forced.

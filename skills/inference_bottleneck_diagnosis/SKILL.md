# Skill 4: Inference Bottleneck Diagnosis (Phase D)

Executable, schema-validated diagnosis built on real profiling evidence, real pinned
source lines and the frozen scaling/acceptance models. Produces a ranked hypothesis
list as structured JSON, never natural-language advice or a proven-code-change decree.

## Files
- `run_skill.py` — standalone CLI (stdlib only; imports Skill 3's real analysis functions)
- `schema.json` — input_schema, output_schema, hypothesis_required_fields, claim_rule
- `example.json` / `example_output.json` — generated from real `experiments/profiling-v2/mixed_r3`

## Evidence pipeline
1. **Profiling summary**: loads a Skill 3 output JSON via `profiling_summary`, or calls
   `skills/gpu_profiling_analysis/run_skill.py:analyze_schedule()` directly on real
   `stats.csv` / `validation.json` / `summary.json` (with cProfile overhead separation and
   cross-scenario attribution distortion flags).
2. **Source location**: resolves the top hotspot's real source lines at pinned commit
   `01efc7ef781391e744ed08c3292817a773d654e6`. If `source_worktree` is supplied, verifies
   its HEAD and calls real `source_tools.read_source` + `source_tools.search_source`.
   Otherwise reads `/tmp/micro-src` (read-only) after checking
   `cache/source/scheduler-source.tar.gz` pax `comment == pinned_commit` and verifying
   the on-disk file SHA-256 against the archive member SHA-256.
3. **H1 scaling comparison**: reads `experiments/microbenchmark/scaling-model.json`
   (`T_schedule_us = alpha + beta * N_scheduled`, pooled R²=0.999592) and the real
   unprofiled wall medians parsed from `experiments/analysis/f03-candidates-and-benchmarks.md §1.2`.
   Reports `predicted_schedule_us`, `unprofiled_wall_baseline_us`,
   `measured_cprofile_inflation_x`, `h1_prediction_vs_wall_pct`, extrapolation warning
   when requests/schedule exceed the fitted N range, and never compares cProfile cumtime
   directly to H1 as wall-clock latency.
4. **Structural bounds and risks**: parses real upper-bound and risk cells from
   `experiments/analysis/f01-hotspot-review.md §4` (e.g. `<2%`, `<3%`, `≤2%`,
   `3-6%(decode)`, `低`/`中`/`中偏高`). Bounds that are decode/prefill-scoped are not
   applied to mixed; distorted rows get `estimated_upper_bound_pct: null`.
5. **Ranked hypotheses**: each entry carries `evidence_paths`, `source_location`,
   `observed_share_pct`, `distortion_flag`, `estimated_upper_bound_pct`,
   `upper_bound_raw`, `upper_bound_scope`, `upper_bound_basis`, `risk`, `risk_raw`,
   concrete `verification_plan` (source_tools.py, scheduler_tests.py, unprofiled
   microbench/aa_driver.py, correctness.py, bench.py + performance_comparison.py,
   thresholds read from `evaluation/acceptance_policy_v2.json`), and
   `claim_status = "hypothesis_unverified_no_measured_ab"` with
   `structural_vs_measured = "structural_upper_bound_only"`.

## "占比高 ≠ 可优化" enforcement
`reject_unmeasured_speedup_claims()` rejects `claimed_speedup_pct` supplied without
real `ab_evidence` (`UNMEASURED_SPEEDUP_CLAIM_REJECTED`) and scans the output for any
numeric speedup/gain claim field. Structural upper bounds are explicitly labelled as
not measured wins; no code change is prescribed as proven beneficial without a measured
unprofiled paired A/B plus correctness pass under the frozen policy v2-frozen-20261224.

## Usage (on chunge, under `~/experiments/inference-optimization-agent`)
```bash
source .venv/bin/activate
python3 skills/inference_bottleneck_diagnosis/run_skill.py --input skills/inference_bottleneck_diagnosis/example.json
# Using a Skill 3 output as input:
python3 skills/gpu_profiling_analysis/run_skill.py --input skills/gpu_profiling_analysis/example.json \
  --output /tmp/skill3_summary.json
python3 skills/inference_bottleneck_diagnosis/run_skill.py \
  --input skills/inference_bottleneck_diagnosis/example.json --profiling-summary /tmp/skill3_summary.json
# Optional real git worktree at pinned commit:
python3 skills/inference_bottleneck_diagnosis/run_skill.py \
  --input skills/inference_bottleneck_diagnosis/example.json --source-worktree /path/to/pinned-worktree
python3 skills/inference_bottleneck_diagnosis/run_skill.py --self-test
```

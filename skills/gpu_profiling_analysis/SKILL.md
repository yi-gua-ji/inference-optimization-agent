# Skill 3: GPU Profiling Analysis (Phase D)

Executable, schema-validated analysis of real profiling artifacts. Two modes, both
calling real existing tools and producing structured JSON — never natural-language
advice or a speedup claim derived from hotspot share.

## Files
- `run_skill.py` — standalone CLI (stdlib only; imports `profile_report.py` from repo root)
- `schema.json` — input_schema, mode_requirements, output_schema, field_notes
- `example.json` / `example_output.json` — real archived `experiments/profiling-v2/mixed_r3` run

## Mode `nsys` (formal GPU kernel activity)
Calls `profile_report.summarize_profile(Path(sqlite), marker)` on a real Nsight Systems
SQLite export produced by `run_profiler.py` (`nsys profile --trace=cuda,nvtx` + `nsys export`).
Reads inside one complete NVTX range (`ioa-benchmark:run-1` by default) and reports
`kernel_count`, `marked_window_ms`, `cumulative_kernel_ms`, per-device active share and
top kernels with `calls`, `total_ms`, `share_pct`.

Caveats emitted in `overhead_separation.notes`:
- `cumulative_kernel_ms` sums per-kernel intervals and can exceed wall time when streams overlap.
- `active_share_of_kernel_span < 0.95` indicates GPU idle gaps (not proof of a CPU bottleneck).
- CUDA kernel names carry no Python caller attribution.

## Mode `schedule` (cProfile diagnostic, overhead separated)
Consumes real `microbench/profile_v2.py` outputs: `stats.csv`, `validation.json`, `summary.json`.
Checks evidence consistency across the three files (scheduled requests/tokens, invalid
iterations) and reports ranked hotspots with every required column:
`function_name`, `source_file`, `line_number`, `ncalls`, `tottime`, `cumtime`,
`callers`, `time_per_call`, `time_per_request`, `pct_of_schedule_time`
(seconds for time fields; `pct_of_schedule_time = tottime / schedule() cumtime * 100`).

Explicit separation:
- `measurement_class = "cprofile_instrumented_diagnostic_only"`.
- `overhead_separation` carries the real `summary.json` notes plus a rough indicator
  `total_profiled_calls * 1.5 us / schedule_cumtime` (~1-2 us/call per
  `experiments/analysis/f01-hotspot-review.md §1.2`), labelled as an estimate, not a measurement.
- `claim_status.measured_speedup_pct` is always `null`. A high percentage is never a speedup.

Attribution distortion detection (data-driven, no hardcoded verdicts):
Reads the archived `{prefill,decode,mixed}_r*/<scenario>/stats.csv` files under
`comparison_root`; for a row with `pct_of_schedule_time >= distortion_min_pct` and
`ncalls >= 100`, flags `distortion_flag=true` when its median `tottime/ncalls` is at
least `distortion_ratio` × the minimum median per-call time of the same location in the
other real scenarios. `distortion_reason` prints the actual real per-call numbers. Relevant
lines of `f01-hotspot-review.md` are attached as `attribution_distortion.review_citations`.

## Usage (on chunge, under `~/experiments/inference-optimization-agent`)
```bash
source .venv/bin/activate
python3 skills/gpu_profiling_analysis/run_skill.py --input skills/gpu_profiling_analysis/example.json
python3 skills/gpu_profiling_analysis/run_skill.py --mode nsys \
  --sqlite agent-runs/profile-128-02/capture.sqlite --marker ioa-benchmark:run-1
python3 skills/gpu_profiling_analysis/run_skill.py --self-test
```

`--self-test` runs `summarize_profile()` on a real archived Nsight SQLite capture and
`analyze_schedule()` on all nine archived `experiments/profiling-v2/{prefill,decode,mixed}_r{1,2,3}`
runs, validates each result against `output_schema`, checks evidence consistency, and
verifies that distortion detection fires from real data while no speedup claim is made.

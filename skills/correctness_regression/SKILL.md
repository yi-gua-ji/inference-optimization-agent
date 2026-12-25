# Correctness Regression (Phase D, Skill 3)

## Purpose
Run structured output-equivalence regression checks by calling the real `correctness.py` collector/comparator and `correctness_faults.py` fault injector. Produces machine-readable checks for dataset identity, model identity, sample ID completeness, `token_ids`, `logprobs`, `finish_reason`, and six injected comparator faults — never hardcodes `passed`.

## When to use
Before accepting any candidate vLLM change (and to verify that the comparator itself is sensitive to corrupted outputs), either offline on archived captures or with a fresh GPU collection.

## Inputs
`example.json` validates against `schema.json` (`$defs.input`):

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `dataset` | string | — | Case corpus, e.g. `experiments/correctness/cases.jsonl` |
| `dataset_sha256` | 64-hex string | — | Expected SHA-256 checked before collection and against capture manifests |
| `model` | string | — | Model path/identity checked against archived `collection.json` before collection |
| `baseline`, `candidate` | string | — | Capture dirs (`manifest.json` + `requests.jsonl`), or candidate dir with `compare_formal.json` |
| `archived_report` | string | — | Optional archived comparator JSON path |
| `collect` | bool | `false` | Call `correctness.collect` (requires GPU) |
| `collect_output`, `limit`, `serial` | — | — | Passed through to `correctness.collect` |
| `max_logprob_delta` | number >= 0 | `0.0` | Logprob tolerance passed to `compare_records` |
| `max_token_mismatches` | int >= 0 | `0` | Allowed mismatched-token requests |
| `fault_injection_check` | bool | `false` | Verify all six faults via `correctness_faults.inject` |

`anyOf` requires either (`baseline` + `candidate`) or (`collect` + `dataset` + `model` + `collect_output`).

## Exact invocation
```bash
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
python3 skills/correctness_regression/run_skill.py \
  --input skills/correctness_regression/example.json \
  --output /tmp/correctness.json
python3 skills/correctness_regression/run_skill.py \
  --input skills/correctness_regression/example.json --fault-injection-check
python3 skills/correctness_regression/run_skill.py --self-test
```

## Execution rules
1. **Pre-collection validation.** `dataset` SHA-256 is computed with `hashlib.sha256` and compared with `dataset_sha256`, capture manifest `dataset_sha256`, and dataset case IDs. `model` identity is checked against `collection.json` command `--model` where available; a non-existent model path/identity blocks collection with `COLLECTION_BLOCKED`.
2. **Real comparator.** Offline raw captures are compared with `correctness.run_correctness(baseline, candidate, max_logprob_delta, max_token_mismatches)`, which enforces identical manifests and calls `compare_records`. Each capture is additionally checked for `sample_ids` completeness vs `manifest["case_ids"]`, `token_ids` bounds/types, `logprobs` length/finiteness and `finish_reason` consistency.
3. **Archived report mode.** When raw `requests.jsonl` is absent (e.g. `acceptance-runs/c4-07-noop-formal-v1/l2-model/`), the real archived `compare_formal.json` is read and `passed` is derived from `all_passed` and per-reference `comparisons`, with `mode: archived_report` and an explicit warning that raw data was not re-run.
4. **Fault-injection check.** `correctness_faults.inject(reference_capture, max_logprob_delta)` injects `truncate`, `replace_token`, `lost_request`, `early_stop`, `logprob`, `swapped_outputs` into memory and calls `compare_records` on each; `all_detected` must be true or the skill reports `COMPARATOR_BLIND_SPOT` and `passed: false`.
5. **No hardcoded verdict.** `status`/`passed` derive solely from the real tool reports and structural checks.

## Outputs
`example_output.json` validates against `schema.json` (`$defs.output`): `status`, `passed`, `checks`, `comparison`, `tolerances`, `fault_injection_check`, `evidence_paths`, `warnings`, `reason_codes`, `mode`, `tool_attribution`.

## Examples
`example.json` compares real archived captures `acceptance-runs/weekend-20261218/correctness/ref-1` and `acceptance-runs/c4-08-patch002-l4/l2-model` on the 100-case corpus with `max_logprob_delta=0.0`, `max_token_mismatches=0`, plus the six-fault check on `ref-1`; all numbers in `example_output.json` come from those files.

## Limitations
- `collect: true` requires CUDA/vLLM/GPU and the model weights; offline and archived modes need no GPU.
- `correctness_faults.py` must be present at the repository root (it operates in memory and does not mutate capture files).
- Tolerances are caller-configured; looser tolerances can hide small numeric drift.

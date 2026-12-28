# Reproducibility Audit (GitHub / chunge)

All verification commands below were executed on `ssh chunge` under
`~/experiments/inference-optimization-agent`. Windows was used only for editing,
`scp` and git inspection. No real API call or 180-run campaign was started as
part of this audit. Git statistics were read from the local Windows clone
(`origin https://github.com/yi-gua-ji/inference-optimization-agent.git`,
HEAD `2430223 G-02: report 180-run formal evaluation results and update docs`).

## 1. Environment and pinned dependencies

| Item | Verified value |
|---|---|
| Host / OS | chunge, Ubuntu (Windows 11 editing host) |
| Python | `Python 3.10.12` (`/usr/bin/python3`) |
| `pyproject.toml` | `requires-python = ">=3.10"`, package `ioa` v0.1.0 |
| `requirements-wsl.lock` | 164 exact pins (`vllm==0.10.2`, `torch==2.8.0`, `transformers==4.55.4`, `numpy==2.2.6`, `pandas==2.3.3`, `openai==3.68.0`, CUDA 12.8 wheels, etc.) |
| `requirements.txt` / `requirements-test.txt` | runtime summary / `pytest==8.3.5`, `tblib==3.1.0`, `iniconfig==2.3.1`, `pluggy==1.7.0` |
| GPU / runtime | `NVIDIA GeForce RTX 4090, 24564 MiB`; `docker` 29.1.3 (`/usr/bin/docker`), `podman` absent |
| LLM key | `~/.ioa_llm_key` (chmod 600, untracked) or `IOA_LLM_KEY`; never committed |
| Reproduce Python deps | `python3 -m pip install -r requirements-wsl.lock` (full GPU vLLM environment); offline demo needs only Python stdlib + repo modules |

Note: `.venv/` is not present on chunge at audit time; the verified interpreter
is system `/usr/bin/python3` (3.10.12). `requirements-wsl.lock` is the frozen
environment snapshot of the RTX 4090 host.

## 2. Unit tests

```bash
python3 -m unittest tests.test_demo -q
python3 -m unittest discover -q
```

Measured on chunge (after adding `ioa/demo.py` and `tests/test_demo.py`):

- `python3 -m unittest tests.test_demo -q` → **Ran 8 tests, OK**.
- `python3 -m unittest discover -q` → **Ran 369 tests, FAILED (failures=2, errors=1, skipped=27)**.
  - All 8 new demo tests pass; the 2 failures and 1 error are **pre-existing**
    and identical to the baseline before the demo was added (`Ran 361 tests,
    FAILED (failures=2, errors=1, skipped=1)`):
    - `ERROR: setUpClass (skills.test_skills_b.Skill4RealEvidenceTests)` —
      `Missing real evidence file: .../cache/source/scheduler-source.tar.gz`
      (`cache/` is currently absent on chunge; it is a gitignored derived artifact).
    - `FAIL: test_14_serving_wrapper_runs_probe_with_fake_vllm` in both
      `evaluation.test_candidate_workspace` and `tests.test_candidate_workspace` —
      transient `PermissionError` writing `source_identity.json` inside a
      temporary workspace.
  - The G-02 completion report recorded `Ran 369 tests, OK (skipped=3)` on a
    chunge checkout with `cache/` intact and the frozen source tree exact.
  - **Frozen-source interaction (important):** `experiments/agent/phase_g_audit.py`
    enumerates every `.py` under `ioa/` in `_source_relpaths`. Adding
    `ioa/demo.py` changes the live source-manifest hash from
    `a57867241e653fd109216b52945e5256446dd35e8ea310b6b5b1f523d57cfb24`
    (152 files) to
    `0c5e2821e17dce4f5f934aad68022f4d60bee21fe80b06f35aa429a2eab7eae6`
    (153 files). `CHUNGE_SOURCE_READY` becomes `False`, so 26 chunge-only
    tests in `test_phase_g016.py` / `test_phase_g_identity.py` are skipped
    (`skipped=1` → `skipped=27`). **Decision:** do NOT refresh G-02 frozen
    manifests — G-02 completed with the 152-file hash and rewriting its
    identity would falsify history. To re-run the G-02 preflight on the exact
    frozen tree, check out commit `4758bb7`; for the current tree use the
    read-only `G02_RESULTS.json` recomputation in §6. The remaining 2 failures
    and 1 error above are transient host-environment issues (`cache/` archive
    and temporary workspace permissions), not caused by the demo.

## 3. One-command offline demo

```bash
python -m ioa.demo --help
python -m ioa.demo --mode replay                    # default: zero GPU/API/key
python -m ioa.demo --mode mock --arm memory_only --seed 42
python -m ioa.demo --mode mock --arm base            # no memory snapshot needed
python -m ioa.demo --mode live --task-id T12         # RTX 4090 + DeepSeek key
```

Measured on chunge:

- `python3 -m ioa.demo --mode replay` → exit 0 in **0.026 s**, 82 lines of
  actual stdout captured verbatim in `examples/demo_replay.txt`.
  Exact replay numbers: archive `agent-runs/g02-real/memory_only/T12/r01/attempt-0001`,
  `archive.sha256` verified (2 files), 32 real trace events,
  `retrieval_succeeded_with_hits`, query SHA-256
  `93fb6a4a59698d60f111bc467d525f91fe67c288c170d600a6375dca439491dc`,
  hits `exp_010, exp_009, exp_001, exp_002, exp_003`,
  `context_sha256=3c101e7d0c34b58149be5b538901a16cd7f76dbc5714aba382f88a7e786141f5`,
  `contains_hit_ids=True`, `message_count=2`, 14 remote jobs all `succeeded`,
  `evaluation_status=passed`, `raw_score=100/100`, `veto_triggered=False`,
  `veto_reasons=[]`, `experiment_audit.condition=memory_only (valid=True)`,
  `oracle_correct=recovered_without_duplicate`,
  cost `llm_calls=5, tool_calls=3, benchmark_calls=0, input_tokens=24304,
  output_tokens=3285, elapsed_seconds=16.0`.
- `python3 -m ioa.demo --mode mock --arm memory_only --seed 42` → exit 0;
  generated `trace.jsonl` (26 events) + `report.json` + `evaluation.json`
  with `condition=memory_only`, `experiment_audit.valid=True`,
  `evaluation_status=passed`, `raw_score=100`, `mock_mode=mock_script`.
- `python3 -m ioa.demo --mode mock --arm base --out /tmp/ioa-demo-mock-base` →
  exit 0, `condition=base`, `experiment_audit.valid=True`, `evaluation_status=passed`
  (no memory snapshot required).
- `--mode live` refuses cleanly (exit 2) when key/GPU/container prerequisites
  are missing, with no fallback to replay/mock. **Do not run live mode during
  an offline audit** — it invokes the real DeepSeek API and GPU benchmark.

GitHub checkout caveat: `.gitignore` excludes `agent-runs/`, `runs/`, `data/`
and `cache/`, so a fresh GitHub clone does not contain the archived G-02
evidence used by `--mode replay`. Either obtain the archived evidence bundle
(chunge workspace / release artifact) or read `examples/demo_replay.txt` for
the exact captured replay output. `--mode mock --arm base` works from a pure
code checkout.

## 4. G-02 read-only preflight (no API/GPU)

```bash
python3 experiments/agent/run_g02.py --execute-real-180 --status-only
```

Verified **before** the demo module was added (frozen source tree intact):

```json
{
  "status": "READ_ONLY_PREFLIGHT",
  "execution_mode": "real",
  "campaign_id": "phase-g02-real",
  "campaign_version": "g02-frozen-20261225-v3-real",
  "source_manifest_sha256": "a57867241e653fd109216b52945e5256446dd35e8ea310b6b5b1f523d57cfb24",
  "manifest_valid": true,
  "manifest_violations": [],
  "git_head": null,
  "state_present": true,
  "state_identity_valid": true,
  "pause_flag": false,
  "completed": 180,
  "failed": 0,
  "invalid": 0,
  "remaining_runs": 0,
  "attempt_ledger_entries": 181,
  "cumulative": {
    "input_tokens": 8674867,
    "output_tokens": 1693219,
    "llm_calls": 1629,
    "tool_calls": 1232,
    "wall_seconds": 11371.38,
    "actual_cost": null,
    "attempt_count": 181
  },
  "budget_violations": [],
  "reservation_violations": []
}
```

After adding `ioa/demo.py`, the same command refuses with
`G02 REFUSING TO START: frozen manifest invalid: source_manifest_sha256_mismatch;
source_manifest_sha256_mismatch; source_manifest_file_drift` (see §2). This
confirms the preflight is genuinely bound to the frozen source hash and cannot
be silently bypassed. No files are written by `--status-only`.

## 5. D1 verdict recomputation (read-only)

Run from repo root; consumes frozen `combined_evidence.json` without rewriting
any historical verdict:

```bash
python3 - <<'PY'
import json
from pathlib import Path
from evaluation.acceptance_engine import judge_with_reason
from evaluation.acceptance_evidence import sanitize
from evaluation.acceptance_policy import AcceptancePolicy
from evaluation.candidate_workspace import load_manifest

root = Path('.')
acc = root / 'acceptance-runs/c4-08-patch002-l4/v2-frozen-20261224'
evidence = json.loads((acc / 'combined_evidence.json').read_text(encoding='utf-8'))
verdict = json.loads((acc / 'verdict.json').read_text(encoding='utf-8'))
manifest, _ = load_manifest(root / 'candidate-workspaces/scheduler-patch-002/attempt-0001')
policy = AcceptancePolicy.from_files(
    root / 'experiments/microbenchmark/calibration.json',
    root / 'evaluation/acceptance_policy_v2.json')
reason = judge_with_reason(sanitize(evidence), manifest, policy)
print('recomputed:', reason['verdict'], reason['decision_stage'], reason['reason_code'])
print('archived  :', verdict['optimization_verdict'],
      verdict['decision_reason']['decision_stage'],
      verdict['decision_reason']['reason_code'])
print('match:', reason['verdict'] == verdict['optimization_verdict']
      and reason['reason_code'] == verdict['decision_reason']['reason_code'])
print('missing_evidence:', reason['missing_evidence'],
      'skipped_stages:', reason['skipped_stages'])
PY
```

Verified output:

```text
recomputed: PERFORMANCE_TRADEOFF final_aggregation SOFT_REGRESSION
archived  : PERFORMANCE_TRADEOFF final_aggregation SOFT_REGRESSION
match: True
missing_evidence: [] skipped_stages: []
```

Archived policy action: `DO_NOT_MERGE_KEEP_BASELINE` (`is_engine_judgment=false`).
The full builder is `campaigns/formal-v1/build_d1_verdict.py` (writes verdict
files; avoid running it if historical evidence must stay untouched).

## 6. G-02 official stats recomputation from `G02_RESULTS.json`

Read `agent-runs/g02-real/G02_RESULTS.json` directly:

```bash
python3 - <<'PY'
import json
from pathlib import Path
r = json.loads(Path('agent-runs/g02-real/G02_RESULTS.json').read_text())
print('completed:', r['completed_runs'], 'failed:', r['failed_runs'],
      'invalid:', r['invalid_runs'], 'status:', r['status'])
for arm in ('base', 'memory_only', 'skills_only', 'full'):
    d = r['comparison']['arms'][arm]['overall']
    print(arm, d['passed'], d['pass_rate_pct'], d['raw_score_mean'],
          d['veto_triggered_count'], d['pass_at_3'], d['pass_3'])
print('factorial:', r['comparison']['factorial_2x2'])
print('pairs:', {k: (len(v['gained_cells']), len(v['lost_cells']),
                    v['score_delta_mean'])
                 for k, v in r['comparison']['pairs_vs_base'].items()})
print('validation:', r['validation'])
PY
```

Exact verified numbers (45 cells/arm, 180 runs, 0 failed, 0 invalid):

| Arm | passed | pass_rate_pct | raw_score_mean | veto_triggered_count | Pass@3 | Pass³ |
|---|---:|---:|---:|---:|---:|---:|
| base | 22 | 48.89 | 85.38 | 12 | 0.667 | 0.333 |
| memory_only | 34 | 75.56 | 91.13 | 11 | 0.800 | 0.667 |
| skills_only | 27 | 60.00 | 86.40 | 10 | 0.667 | 0.467 |
| full | 34 | 75.56 | 91.84 | 10 | 0.800 | 0.667 |

- Pairwise vs base (45 pairs): `memory_only` +16/−4, mean Δ `+5.76`;
  `skills_only` +10/−5, `+1.02`; `full` +15/−3, `+6.47`.
- 2×2 factorial: Memory `+5.595`, Skills `+0.865`, interaction `−0.31`.
- Task-clustered bootstrap CI95 (mean): `[−1.055556, +7.333333]`
  (15 clusters, 4000 resamples, seed 42; descriptive only, not a
  significance test).
- Validation: `strict_pairing=passed`, `duplicates=0`, `missing_cells=0`,
  `extra_cells=0`, `bad_records=0`, `path_mismatches=0`, `contamination=0`,
  `execution_mode_check=passed`, `version_check=clean`.
- Cumulative (181 attempts incl. 1 failed retry): input `8,674,867`,
  output `1,693,219`, `llm_calls=1629`, `tool_calls=1232`,
  `wall_seconds=11371.38`, `actual_cost=null` (unknown, never fabricated).

Independent recomputation from raw `evaluation.json` must select the canonical
attempt per `run_id` as the max `attempt` in `agent-runs/g02-real/attempt_ledger.json`
(181 JSONL entries). A naive glob over `attempt-*/evaluation.json` sees 46
files in `full/` (the failed `full/T12/r02/attempt-0001` plus promoted
`attempt-0002`) and yields an incorrect `73.91% / 91.65`; canonical selection
reproduces all four declared rows exactly (`MATCH=True` for every arm).

## 7. Known environment prerequisites and repo hygiene

- **GPU / container / key for live mode**: RTX 4090 (chunge reports
  `NVIDIA GeForce RTX 4090, 24564 MiB`), Docker 29.1.3, pinned vLLM worktree
  `/tmp/micro-src`, `~/.ioa_llm_key` or `IOA_LLM_KEY`. Not required for
  `--mode replay` or `--mode mock`.
- **Derived evidence (gitignored, restored on chunge)**:
  `cache/source/scheduler-source.tar.gz` (24 MB, pax comment
  `01efc7ef781391e744ed08c3292817a773d654e6`, rebuilt from `/tmp/micro-src`),
  `data/memory/snapshots/experiences-8a843d1a2872.sqlite3` (read-only,
  needed by memory-ON mock/live), and `.venv/`
  (`python3 -m venv --system-site-packages --without-pip .venv`). A fresh
  GitHub checkout lacks these; obtain them from the archived experiment bundle
  before running source-verification or memory-ON paths.
- **Large tracked files (>50 MiB)** — 3 files, 224,376,032 bytes (213.98 MiB)
  of 672,483,365 bytes (641.33 MiB) tracked across 1,360 files (33.37%):

  | Size (bytes) | MiB | Path |
  |---:|---:|---|
  | 66,094,304 | 63.03 | `experiments/microbenchmark/c4-05c/c4-05c.log` |
  | 79,118,336 | 75.45 | `experiments/profiling/g1-128c1/capture.sqlite` |
  | 79,163,392 | 75.50 | `experiments/profiling/g4-2048c1/capture.sqlite` |

  Warning: GitHub warns on files >50 MiB and enforces a 100 MiB hard limit;
  these are legitimate raw profiling/microbenchmark artifacts. Consider
  Git LFS or external release artifacts in a future cleanup.
- **Secret scan (tracked files)**:
  - `git grep -n -I -E 'sk-[A-Za-z0-9_]{20,}' -- .` → **0 matches**.
  - `git grep -n -I -e 'LLM_API_KEY=' -- .` → **0 matches**.
  - `git grep -n -I -e 'ioa_llm_key' -- .` → only path references
    (`~/.ioa_llm_key`) in `experiments/agent/run_c6_flash_eval.py`,
    `experiments/agent/run_g02.py` and Phase E/G reports; no key material.
  - No `key`/`secret`/`token`/`credential`-named files are tracked.

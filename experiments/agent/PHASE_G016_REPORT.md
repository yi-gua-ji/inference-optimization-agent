# Phase G-01.6 — G-02 Runner Reliability Hardening Report

Date: 2026-12-25. All execution and tests were performed on `ssh chunge` under
`~/experiments/inference-optimization-agent`. Windows was used only for editing,
`scp` and git commits. No real DeepSeek API call was made and the 180-run real
campaign was **not** started. Task answers, scoring rules, prompt text,
`evaluation/tasks.json`, `evaluation/oracles/tasks.json` and historical raw data
(`agent-runs/c6-eval/`, `agent-runs/phase-g-pilot*`, `agent-runs/phase-g-mock/`,
`agent-runs/g02-mock-rehearsal/`) were left untouched.

## 1. Commits and frozen identity

- Commit 1 (`31b6161`): P0-1 + P0-2 — `execution_mode` frozen identity, dual
  mode identity blocks, live `source_manifest.json` validation, mode-bound
  resume evidence and formal statistics.
- Commit 2 (`2e32731`): P0-3 + P1 — clean
  per-attempt directories, immutable `attempt_ledger.json`, ledger-based budget
  rebuild, pre-run reservation, 60 s heartbeat, Real-mode safeguards and
  `COMPLETED` gating.

Final frozen identity (validated on chunge with `git_head_commit()=None`):

| Field | Value |
|---|---|
| `campaign_manifest.json` SHA-256 | `ddf2fbd199c4567471e9b20630c00bdee9aed5d021ac7efd3f5bea0a41d74f00` |
| `source_manifest.json` file count | 174 |
| `source_manifest_sha256` | `1c82e36fa19b8dcd4cbcd1a82a4251f3fad7e938ca4b42d9990514215b4bd2dc` |
| `git_commit` (development provenance, e3c51cc) | `e3c51cc6efa5a1fa1f8bddf6279b5cbe7206d47b` |
| `random_seed` / `repeats` / `task_order` | `20261225` / `3` / 180 entries (45 blocks) |

Formal **Real** identity block:

| Field | Value |
|---|---|
| `campaign_id` | `phase-g02-real` |
| `campaign_version` | `g02-frozen-20261225-v3-real` |
| `execution_mode` | `real` |
| `out_root` | `agent-runs/g02-real` |
| `arm_config_sha256.base` | `57e267c1de3b754d8a4fcc09d7d79eeab7203c62b357c08e40f1108ab919955b` |
| `arm_config_sha256.memory_only` | `328c8d146f2c78e1c73dd693189e120936baae5fd767fc90a81f9e1448377eba` |
| `arm_config_sha256.skills_only` | `e13035aba4b415431e625d902438eb166de667ce3964b1023aa768432563570b` |
| `arm_config_sha256.full` | `3db0fc4f2d1db04207e3317e3d3e5dd469b2e580bb87e08e3cccd1ffef0873a9` |

Frozen **Mock** identity block (distinct from Real, same source hash):

| Field | Value |
|---|---|
| `campaign_id` | `phase-g02-mock` |
| `campaign_version` | `g02-frozen-20261225-v3-mock` |
| `execution_mode` | `mock` |
| `out_root` | `agent-runs/g02-mock` (verification uses `agent-runs/g02-mock-016`) |
| `arm_config_sha256.base` | `a0b005ffed0dd609bbe5bb45a3a8a2d717f08a2ab5b16804683f00695dc66193` |
| `arm_config_sha256.memory_only` | `42fbe1601c7c4189cce82ed31813bf6361d5f909a7846efeab90b43978f91e41` |
| `arm_config_sha256.skills_only` | `e71081b7a55f79dbad00267ccd7d603ca936ba86c4fb968f7ab1f8d38f2ad977` |
| `arm_config_sha256.full` | `344a6dd6c6b0586f2275835a9da4f674c4f2e26a98f1a90c9a032ebc5e6ea6ba` |

`source_manifest.json` enumerates 174 execution-relevant files (`.py`,
`SKILL.md`, `schema.json`, task/oracle/config JSON) and excludes `agent-runs/`,
`runs/`, `acceptance-runs/`, `archives/`, `data/`, `cache/`, `__pycache__`,
`.venv/`, `*key*`, and both manifests themselves (no circular hash).
`validate_manifest()` requires live recomputation of `source_manifest_sha256`;
`git_head_commit()=None` on chunge does not bypass validation.

## 2. Unit test counts

- chunge `python3 -m unittest discover -q`: **Ran 369 tests, OK (skipped=3)**
  (final verification after all workers finished; an earlier parallel run saw
  2 transient `test_14_serving_wrapper_runs_probe_with_fake_vllm` permission
  failures from concurrent temp-workspace access, not reproducible alone).
- Windows `python -m unittest discover -s <repo> -t <repo> -q`:
  **Ran 332 tests, FAILED (failures=4, errors=10, skipped=26)**. All failures
  and errors are pre-existing environment limitations on the editing-only
  host: missing server-side artifacts (`weekend/aa_weekend_summary.json`,
  `smoke.json`, capture dirs) and POSIX paths (`/home/ycg/...`), plus
  chunge-only live-source tests skipped. All formal results use chunge.

## 3. 180-run Mock verification (frozen mock identity)

Command: `python3 experiments/agent/run_g02.py --dry-run-mock --out-root agent-runs/g02-mock-016`

- `status=MOCK_COMPLETED`, `completion_gate.status=MOCK_COMPLETED`, 0 violations.
- `180/180` `evaluation.json` with `experiment_audit.valid=True` and
  `condition != INVALID_EXPERIMENT`; `0 INVALID_EXPERIMENT`.
- `strict_pairing=passed`, `duplicates=0`, `missing_cells=0`, `extra_cells=0`,
  `bad_records=0`, `path_mismatches=0`, `contamination=0`,
  `version_check=clean`, `execution_mode_check=passed`.
- `execution_mode=mock` on 180/180 evaluation rows, `mock_mode=mock_script` on
  180/180, `campaign_version=g02-frozen-20261225-v3-mock` on 180/180, 4 distinct
  arm hashes matching the frozen mock block.
- `attempt_ledger.json`: 180 append-only entries, 180 independent
  `attempt-0001` directories, 180 promoted canonical cell evaluations.
- Cumulative: `input_tokens=468897`, `output_tokens=0`, `llm_calls=180`,
  `tool_calls=0`, `wall_seconds=10.17`, `actual_cost=None` (no price table).
- Launch log: `agent-runs/g02-mock-016.launch.log`.

## 4. Simulation results (logs preserved in `agent-runs/g02-simulations/`)

| # | Simulation | Result | Log |
|---|---|---|---|
| 1 | Interrupt after 8/30 runs (SIGKILL), `--resume --max-runs 30` | 30/30 completed; ledger 30 entries; cumulative `77690` input / 30 llm_calls equals ledger rebuild with no double counting | `01-interrupted-resume.json` |
| 2 | First attempt 60000 input tokens fails, second 45000 succeeds | ledger `[60000, 45000]`, cumulative `105000` (not `45000`); failed scene preserved immutably | `02-failed-retry.json` |
| 3 | Real runner misusing `agent-runs/g02-mock-016` | refused `OUT ROOT NOT PERMITTED`, zero API/GPU, zero file overwrite (SHA-256 tree identical) | `03-real-misusing-mock-dir.txt` |
| 4 | Modify `agent/controller.py` then run runner | refused `source_manifest_sha256_mismatch`; source restored byte-identically; manifest valid again | `04-source-drift.txt` |

Additional counter-example tests in `test_phase_g016.py` cover
`execution_mode=None`, Real resuming 180 Mock records with zero API/GPU/overwrite,
Mock inheriting Real evidence, CLI mutual exclusion, source drift (Runner,
Controller, missing source file), circular hash exclusion, `--no-flock` and
frozen-policy overrides in Real, 3 consecutive infra failures pause, auth
failure pause, reservation check, mixed Mock evidence in Real, `COMPLETED`
gating with invalid/missing/extra cells, and 60 s heartbeat thread.

## 5. Read-only preflight (formal Real, no API call)

`python3 experiments/agent/run_g02.py --execute-real-180 --status-only` returned:

- `manifest_valid=true`, `manifest_violations=[]`, `git_head=null`,
  `state_present=false`, `pause_flag=false`, `remaining_runs=180`,
  `attempt_ledger_entries=0`, `budget_violations=[]`,
  `reservation_violations=[]`, all cumulative counters 0, `actual_cost=null`.
- Nothing written; no API key or GPU lock required.

## 6. Resource budget (to be confirmed before formal launch)

| Resource | Total cap | Conservative reserve / run | Basis |
|---|---:|---:|---|
| Input tokens | 18,000,000 | 100,000 | pilot-v2 mean 63,299, ~1.58x headroom |
| Output tokens | 4,000,000 | 22,000 | pilot-v2 mean 13,625, ~1.61x headroom |
| Wall time | 57,600 s (16 h) | 320 s | pilot-v2 mean 140.5 s, ~2.3x headroom |
| Actual cost | `None` (unknown) | `None` | `price_table=null`; never fabricated |

The runner reserves the conservative per-run estimate against remaining
unfinished cells before each launch and pauses immediately on insufficient
balance, auth failure, or 3 consecutive infrastructure failures. Nonzero exit
is returned on budget exhaustion, incomplete matrix, identity mismatch or
comparison rejection. `COMPLETED` requires 180/180 valid runs, 0
`INVALID_EXPERIMENT`, 45 complete paired blocks, strict comparison passed, zero
identity errors and zero Mock contamination.

## 7. Four delivery commands (on chunge, venv activated)

1. Formal launch (only after lead authorises and budget is confirmed):
   ```bash
   python3 experiments/agent/run_g02.py --execute-real-180
   ```
2. Read-only status check (no writes, no API/GPU):
   ```bash
   python3 experiments/agent/run_g02.py --execute-real-180 --status-only
   ```
3. Safe pause (writes `pause.flag` only; runner stops before next run):
   ```bash
   python3 experiments/agent/run_g02.py --execute-real-180 --pause
   ```
4. Safe resume (rebuilds cumulative budget from immutable `attempt_ledger.json`):
   ```bash
   python3 experiments/agent/run_g02.py --execute-real-180 --resume
   ```

`--no-flock`, `--max-runs`, `--max-iterations`, `--retry-limit`,
`--budget-override`, `--policy-override`, `--prompt-override` and
`--mock-scripts` are rejected in formal Real mode. `--dry-run-mock` and
`--execute-real-180` are mutually exclusive.

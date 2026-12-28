# Bootstrap on a New Machine

Goal: after cloning `https://github.com/yi-gua-ji/inference-optimization-agent.git`, you can inspect every result, run the offline demo and tests, and resume formal evaluation without access to the original PC.

## Layer 1 — in Git (works immediately after clone)

```bash
git clone https://github.com/yi-gua-ji/inference-optimization-agent.git
cd inference-optimization-agent
python3 -m ioa.demo --mode replay          # real G-02 trace transcript, no GPU/API/key
python3 -m ioa.demo --mode mock --arm base # full Agent loop, no GPU/API/key
python3 -m unittest tests.test_demo -q
python3 scripts/bootstrap_check.py         # asset & SHA-256 audit
```

Included in Git: all source (`ioa/`, `agent/`, `evaluation/`, `microbench/`, `skills/`, `campaigns/`, `experiments/`, `tests/`, `scripts/`), `configs/`, `Dockerfile`, `docker-compose.yml`, `docs/`, `README.md`, `项目书.md`, the compact figures, `examples/demo_replay.txt`, `agent-runs/g02-real/G02_RESULTS.json` summary stats in `experiments/agent/PHASE_G02_RESULTS.md`, and the **frozen read-only experience snapshot** `data/memory/snapshots/experiences-8a843d1a2872.sqlite3`.

## Layer 2 — raw evidence bundles (GitHub Release)

Large raw evidence is distributed as Release assets rather than Git history:

| Asset | Contents | Restore path | Needed for |
|---|---|---|---|
| `g02-real-evidence.zip` | `agent-runs/g02-real/` (180 runs, 181 attempt ledgers, full `trace.jsonl` + `evaluation.json` + `memory_retrieval_audit.json` + `skills_injection_proof.json` + tool artifacts) | `agent-runs/g02-real/` | `ioa.demo --mode replay` with live per-file `archive.sha256` verification; independent recount of G-02 |
| `pinned-source.tar.gz` | Pinned vLLM 0.10.2 source at `01efc7ef781391e744ed08c3292817a773d654e6`, pax comment = revision | `cache/source/scheduler-source.tar.gz` | S4 Skills tests, `scheduler_tests.py`, `search_source`/`read_source` |
| `phase-f-evidence.zip` | `acceptance-runs/`, `candidate-workspaces/`, `archives/records-2026-12-*.zip` | same relative paths | Full Phase F C1/D1 audit and raw verdict recomputation |

```bash
# Download from the latest release (replace TAG with the release tag)
gh release download TAG --dir release-assets
sha256sum -c release-assets/SHA256SUMS
unzip -q release-assets/g02-real-evidence.zip -d .
mkdir -p cache/source && unzip -q release-assets/pinned-source-archive.zip -d cache/source
python3 scripts/bootstrap_check.py --strict
python3 -m ioa.demo --mode replay           # now prints integrity=VERIFIED archive.sha256
```

`scripts/pack_release_assets.py` runs read-only on the chunge workspace to regenerate these bundles with SHA-256 checksums. No API key or model weights are ever included.

## Layer 3 — external prerequisites (only for live mode)

| Item | How to obtain | Required by |
|---|---|---|
| Python deps | `python3 -m pip install -r requirements-wsl.lock` (RTX 4090 host, CUDA 12.8 wheels) | live GPU + container tools |
| Qwen3-8B BF16 weights | public Hugging Face model, place at `models/Qwen3-8B` | `ioa.bench`, `ioa.run_profiler`, correctness collection |
| Docker + NVIDIA runtime | `docker` + `nvidia-container-toolkit`; see [DOCKER.md](DOCKER.md) | containerized benchmark / scheduler tests |
| DeepSeek Flash key | `~/.ioa_llm_key` (chmod 600) or `IOA_LLM_KEY` env var | `ioa.demo --mode live`, G-02/G-03 real runs |

Never commit the key. `ioa.demo --mode live` refuses cleanly (exit 2) when key/GPU/container prerequisites are missing.

## Frozen identities (do not rewrite)

| Item | Value |
|---|---|
| G-02 source manifest SHA-256 | `a57867241e653fd109216b52945e5256446dd35e8ea310b6b5b1f523d57cfb24` (152 files, commit `4758bb7`) |
| G-02 frozen campaign version | `g02-frozen-20261225-v3-real` |
| G-02 development provenance commit | `1c68b27681028e617221df1eda95bf424ffa7fec` |
| Frozen memory snapshot SHA-256 | starts with `8a843d1a2872` (`data/memory/snapshots/experiences-8a843d1a2872.sqlite3`) |
| Captured replay transcript SHA-256 | `0a1e42983c735d412c9c3038f484bbe3004f2900773488a3e39a5afba8e09226` |
| Pinned vLLM commit | `01efc7ef781391e744ed08c3292817a773d654e6` |

Adding future source files intentionally changes the live source hash. G-02 frozen manifests stay immutable; use `git checkout 4758bb7` for exact G-02 preflight, or recompute G-02 official stats from `G02_RESULTS.json` (see [REPRODUCIBILITY.md](REPRODUCIBILITY.md) §6).

## Continue the work

```bash
python3 -m unittest discover -q
python3 experiments/agent/run_g02.py --execute-real-180 --status-only  # on frozen tree
python3 -c "import json;d=json.load(open('agent-runs/g02-real/G02_RESULTS.json'));print(d['status'],d['validation'])"
```

Report index: [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md), [RESUME_VARIANTS.md](RESUME_VARIANTS.md), [INTERVIEW_PREP.md](INTERVIEW_PREP.md), [REPRODUCIBILITY.md](REPRODUCIBILITY.md), [DOCKER.md](DOCKER.md), [PHASE_G02_RESULTS.md](../experiments/agent/PHASE_G02_RESULTS.md).

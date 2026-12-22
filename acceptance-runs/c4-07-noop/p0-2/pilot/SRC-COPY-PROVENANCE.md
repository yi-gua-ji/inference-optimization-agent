# D2 pilot source copy — provenance and rebuild record

The directory `src-copy-base/` was a **temporary full copy of the pinned
vLLM source tree** used by the C4-07.5 P0-2 D2 diagnostic
("independent same-source copy vs original"). It is reproducible and is
therefore NOT tracked in Git (see `.gitignore`). Its experiment results,
environment telemetry and pilot deltas ARE tracked in this directory.

## What it was

- D2-ap worktree: `acceptance-runs/c4-07-noop/p0-2/pilot/src-copy-base`
- Source of the copy: `/tmp/micro-src` on chunge (pinned baseline source)
- Copy command (from `pilot.sh`): `cp -a /tmp/micro-src "$OUT/src-copy-base"`
  where `$OUT = acceptance-runs/c4-07-noop/p0-2/pilot`
- Created: 2026-12-22T10:28:26+08:00 (see `env-D2-ap.txt`)
- Purpose: verify that a byte-identical independent source copy does not
  change scheduling behaviour (D2 result: S1 +1.72%, S2 +0.98%, S4 -0.92%,
  all within noise; see `pilot_deltas.json`).

## Identity evidence (kept in Git)

- Pinned baseline scheduler SHA-256: `caafaae52e1984c9cc0bb157e19b114ab008b51b730412af89a111ee0a70f42a`
- Wheel scheduler SHA-256: `2bd28fc32cea71370298bb8da0d9a0bbd163ab315b2c6428540131e3999a255f`
  (identical content to pinned source modulo CRLF/LF line endings)
- noop candidate scheduler SHA-256: `3041a6e3a25902141063cdd3157523844d4eab8d9a235f03a50805dcd2c02744`
- Per-arm config SHA-256 / runner SHA-256 / Golden digests: `pilot_deltas.json`
- Base commit recorded in candidate manifests: see
  `candidate-workspaces/*/attempt-*/manifest.json` on chunge (base commit
  pinned at acceptance campaign creation).

## Rebuild on chunge

```bash
cd ~/experiments/inference-optimization-agent
cp -a /tmp/micro-src acceptance-runs/c4-07-noop/p0-2/pilot/src-copy-base
sha256sum acceptance-runs/c4-07-noop/p0-2/pilot/src-copy-base/vllm/v1/core/sched/scheduler.py
# expect caafaae52e1984c9cc0bb157e19b114ab008b51b730412af89a111ee0a70f42a
```

The original copy on chunge is left in place; nothing was deleted locally.

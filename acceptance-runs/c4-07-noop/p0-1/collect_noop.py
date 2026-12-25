"""C4-07.5 P0-1: collect real model outputs under the isolated noop candidate
source, reusing the installed wheel's native extensions.

Usage (on the GPU server, from the project root):
    source .venv/bin/activate
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures \
      python acceptance-runs/c4-07-noop/p0-1/collect_noop.py \
        experiments/correctness/cases.jsonl \
        acceptance-runs/c4-07-noop/l2-model/a \
        models/Qwen3-8B

The wrapper loads the candidate source with microbench.scheduler_fixture
._ensure_worktree BEFORE correctness.collect() imports vllm, then records the
actual scheduler file and its SHA-256 from the process that will run the LLM.
No public vllm environment is modified.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path("/home/ycg/experiments/inference-optimization-agent")
os.chdir(str(ROOT))
sys.path.insert(0, str(ROOT))
NOOP = ROOT / "candidate-workspaces/noop/attempt-0003/source"
EXPECTED_SHA = "3041a6e3a25902141063cdd3157523844d4eab8d9a235f03a50805dcd2c02744"


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: collect_noop.py <dataset> <output> <model>")
    dataset, out, model = (Path(a).resolve() for a in sys.argv[1:])

    from microbench.scheduler_fixture import _ensure_worktree
    _ensure_worktree(str(NOOP.resolve()))

    from evaluation.source_identity import probe_source_identity
    probe = probe_source_identity(worktree=str(NOOP),
                                  role="p0-1-noop-model-correctness")
    out.mkdir(parents=True, exist_ok=True)
    (out / "source_probe.json").write_text(
        json.dumps(probe, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    assert probe["vllm_available"], probe
    assert Path(probe["scheduler_file"]).resolve().is_relative_to(
        NOOP.resolve()), probe
    assert probe["scheduler_sha256"] == EXPECTED_SHA, probe
    print("PROBE_SCHED", probe["scheduler_file"],
          probe["scheduler_sha256"], flush=True)

    import ioa.correctness
    correctness.collect(dataset, out, model, limit=None, serial=True)
    print("COLLECT_DONE", out, flush=True)


if __name__ == "__main__":
    main()

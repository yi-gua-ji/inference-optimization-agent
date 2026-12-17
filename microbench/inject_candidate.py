"""Create candidate worktrees with CONTROLLED, isolated modifications for
negative-control acceptance experiments (C4-05-B/C). The pristine source
is never touched; each candidate is a full copy with exactly one edit.

    python -m microbench.inject_candidate --source /tmp/micro-src \
        --target /tmp/micro-src-c15 --mode degrade --degrade-us 50
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

SCHED_REL = "vllm/v1/core/sched/scheduler.py"


def scheduler_sha(worktree):
    return hashlib.sha256((Path(worktree) / SCHED_REL)
                          .read_bytes()).hexdigest()


WRAP = '''    def schedule(self) -> SchedulerOutput:
{body}
        return self._ioa_original_schedule()

    def _ioa_original_schedule(self) -> SchedulerOutput:'''


def patch_scheduler(worktree, mode, degrade_us):
    sched = Path(worktree) / SCHED_REL
    text = sched.read_text(encoding="utf-8")
    marker = "    def schedule(self) -> SchedulerOutput:"
    if marker not in text:
        raise SystemExit(f"schedule() entry not found in {sched}")
    if mode == "degrade":
        body = (f"        import time as _time\n"
                f"        _t0 = _time.perf_counter()\n"
                f"        while _time.perf_counter() - _t0 < "
                f"{degrade_us} / 1e6:\n"
                f"            pass")
    elif mode == "semantic":
        body = ("        try:\n"
                "            self.waiting.reverse()\n"
                "        except Exception:\n"
                "            pass")
    elif mode == "broken":
        body = "        this line is not valid python"
    else:
        raise SystemExit(f"unknown mode {mode}")
    text = text.replace(marker, WRAP.format(body=body), 1)
    sched.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--mode", required=True,
                        choices=["degrade", "semantic", "broken",
                                 "pristine-copy"])
    parser.add_argument("--degrade-us", type=int, default=0)
    args = parser.parse_args()
    target = Path(args.target)
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(args.source, target, symlinks=True,
                    ignore=shutil.ignore_patterns(".git", "__pycache__"))
    source_sha = scheduler_sha(args.source)
    if args.mode != "pristine-copy":
        patch_scheduler(target, args.mode, args.degrade_us)
    record = {"mode": args.mode, "degrade_us": args.degrade_us,
              "source_scheduler_sha256": source_sha,
              "candidate_scheduler_sha256": scheduler_sha(target)}
    (target / "candidate_identity.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record))


if __name__ == "__main__":
    main()

"""Generate the real unified diff for F-03/F-04 D1 (scheduler-patch-002).

Single optimization hypothesis: avoid the redundant per-call tuple/list
reconstruction and all(len(group)==0...) generator in
KVCacheBlocks.get_block_ids, which is invoked once per cached request per
schedule step from Scheduler._make_cached_request_data. Output remains a
fresh defensive copy per call (no cross-step shared mutable list).

Modifies ONLY:
  - vllm/v1/core/kv_cache_manager.py
  - vllm/v1/core/sched/scheduler.py (invariant documentation only)

Run on the server from the project root:
    .venv/bin/python acceptance-runs/c4-08-patch002/make_d1_diff.py
"""
import difflib
import hashlib
from pathlib import Path

ACC = Path("acceptance-runs/c4-08-patch002")
BASE = Path("/tmp/micro-src")

FILES = ("vllm/v1/core/kv_cache_manager.py",
         "vllm/v1/core/sched/scheduler.py")

OLD_GET_BLOCK_IDS = """        if allow_none and all(len(group) == 0 for group in self.blocks):
            return None
        return tuple([blk.block_id for blk in group] for group in self.blocks)
"""

NEW_GET_BLOCK_IDS = """        # Fast path for the common single-group case: build the block_id
        # list directly in this frame instead of constructing an outer
        # generator/tuple comprehension plus an all(len(group) == 0 ...)
        # generator. Each call returns a fresh list (defensive copy) so
        # callers cannot mutate any internal state across schedule steps.
        groups = self.blocks
        if len(groups) == 1:
            group = groups[0]
            num_blocks = len(group)
            if num_blocks == 0:
                return None if allow_none else ([],)
            if num_blocks == 1:
                return ([group[0].block_id],)
            block_ids = []
            append = block_ids.append
            for blk in group:
                append(blk.block_id)
            return (block_ids,)
        if allow_none and all(not group for group in groups):
            return None
        result = []
        for group in groups:
            block_ids = []
            append = block_ids.append
            for blk in group:
                append(blk.block_id)
            result.append(block_ids)
        return tuple(result)
"""

OLD_CACHED_CALL = """            new_block_ids.append(
                req_to_new_blocks[req_id].get_block_ids(allow_none=True))
"""

NEW_CACHED_CALL = """            # Per-step delta: req_to_new_blocks[req_id] owns only the blocks
            # allocated for this request in this step. get_block_ids returns a
            # fresh list each call, so no mutable block_id list is shared
            # across steps (safe under allocate/free/preemption/recompute).
            new_block_ids.append(
                req_to_new_blocks[req_id].get_block_ids(allow_none=True))
"""


def main():
    lines = []
    replacements = {
        "vllm/v1/core/kv_cache_manager.py":
            (OLD_GET_BLOCK_IDS, NEW_GET_BLOCK_IDS),
        "vllm/v1/core/sched/scheduler.py":
            (OLD_CACHED_CALL, NEW_CACHED_CALL),
    }
    for rel in FILES:
        original = (BASE / rel).read_text(encoding="utf-8")
        old, new = replacements[rel]
        count = original.count(old)
        if count != 1:
            raise SystemExit(f"{rel}: expected 1 match, got {count}")
        patched = original.replace(old, new, 1)
        lines.extend(difflib.unified_diff(
            original.splitlines(keepends=True),
            patched.splitlines(keepends=True),
            fromfile=f"a/{rel}", tofile=f"b/{rel}"))
    payload = "".join(lines)
    if not payload.endswith("\n"):
        payload += "\n"
    out = ACC / "d1-block-ids.diff"
    out.write_text(payload, encoding="utf-8")
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    print("wrote", out, "bytes", len(out.read_bytes()),
          "patch_sha256", sha)
    print(payload)


if __name__ == "__main__":
    main()

"""Diagnostic (server-only): measure real KVCacheBlocks.get_block_ids cost
under the real S7-D schedule path vs the F03 synthetic 8-block model.

Never imported into the candidate patch; evidence only.
"""
import gc
import statistics
import time

from microbench.scheduler_fixture import _ensure_worktree, build_state

_ensure_worktree("/tmp/micro-src")

from profile_v2 import advance_running_requests  # noqa: E402
from vllm.v1.core.kv_cache_manager import KVCacheBlocks  # noqa: E402
from vllm.v1.core.kv_cache_utils import KVCacheBlock  # noqa: E402

ORIG = KVCacheBlocks.get_block_ids


def fast_single_group(self, allow_none=False):
    groups = self.blocks
    if len(groups) == 1:
        group = groups[0]
        if not group:
            return None if allow_none else ([],)
        return ([blk.block_id for blk in group],)
    if allow_none and all(not group for group in groups):
        return None
    return tuple([blk.block_id for blk in group] for group in groups)


def fast_inline_loop(self, allow_none=False):
    groups = self.blocks
    if len(groups) == 1:
        group = groups[0]
        if not group:
            return None if allow_none else ([],)
        ids = []
        append = ids.append
        for blk in group:
            append(blk.block_id)
        return (ids,)
    if allow_none and all(not group for group in groups):
        return None
    result = []
    for group in groups:
        ids = []
        append = ids.append
        for blk in group:
            append(blk.block_id)
        result.append(ids)
    return tuple(result)


def fast_direct_one(self, allow_none=False):
    groups = self.blocks
    if len(groups) == 1:
        group = groups[0]
        n = len(group)
        if n == 0:
            return None if allow_none else ([],)
        if n == 1:
            return ([group[0].block_id],)
        ids = []
        append = ids.append
        for blk in group:
            append(blk.block_id)
        return (ids,)
    if allow_none and all(not group for group in groups):
        return None
    result = []
    for group in groups:
        ids = []
        append = ids.append
        for blk in group:
            append(blk.block_id)
        result.append(ids)
    return tuple(result)


class CachedKVCacheBlocks(KVCacheBlocks):
    _cached_blocks = None
    _cached_ids = None

    def get_block_ids(self, allow_none=False):
        groups = self.blocks
        cached = self._cached_blocks
        if cached is None or len(cached) != len(groups):
            self._cached_blocks = tuple(tuple(g) for g in groups)
            self._cached_ids = tuple([b.block_id for b in g] for g in groups)
        else:
            nb, ni = [], []
            for old, ids, g in zip(cached, self._cached_ids, groups):
                p = 0
                lim = min(len(old), len(g))
                while p < lim and old[p] is g[p]:
                    p += 1
                if p == len(old) and p == len(g):
                    nb.append(old)
                    ni.append(ids)
                else:
                    nb.append(tuple(g))
                    ni.append(ids[:p] + [b.block_id for b in g[p:]])
            self._cached_blocks = tuple(nb)
            self._cached_ids = tuple(ni)
        result = tuple(ids.copy() for ids in self._cached_ids)
        if allow_none and all(not ids for ids in result):
            return None
        return result


def collect_real_boxes():
    wl = {"queued_requests": 64, "prompt_tokens": 128,
          "max_num_seqs": 128, "max_num_batched_tokens": 8192,
          "kind": "decode"}
    s = build_state("/tmp/micro-src", wl)
    out0 = s.schedule()
    advance_running_requests(s, out0, simulated_tokens=1)
    boxes = []

    def spy(self, allow_none=False):
        boxes.append(self)
        return ORIG(self, allow_none)

    KVCacheBlocks.get_block_ids = spy
    try:
        s.schedule()
    finally:
        KVCacheBlocks.get_block_ids = ORIG
    return boxes


def time_calls(boxes, fn, reps=200, rounds=7):
    out = []
    for _ in range(rounds):
        gc.disable()
        t0 = time.perf_counter_ns()
        for _ in range(reps):
            for b in boxes:
                fn(b, True)
        t1 = time.perf_counter_ns()
        gc.enable()
        out.append((t1 - t0) / 1e3 / len(boxes))
    return round(statistics.median(out), 5)


def main():
    boxes = collect_real_boxes()
    lens = {}
    for b in boxes:
        key = tuple(len(g) for g in b.blocks)
        lens[key] = lens.get(key, 0) + 1
    print("real boxes:", len(boxes), "lens distribution:", lens)
    assert all(ORIG(b, True) == fast_single_group(b, True) for b in boxes)
    variants = (("orig", ORIG), ("fast_single", fast_single_group),
                ("fast_inline", fast_inline_loop),
                ("fast_direct_one", fast_direct_one))
    for label, fn in variants:
        assert all(ORIG(b, True) == fn(b, True) for b in boxes)
        assert all(ORIG(b, False) == fn(b, False) for b in boxes)
        print("real 1-block", label, "us/64calls",
              time_calls(boxes, fn, reps=50, rounds=7))

    pool = [KVCacheBlock(block_id=i) for i in range(16)]
    syn = [CachedKVCacheBlocks((list(pool[:8]),)) for _ in range(64)]
    for label, fn in variants:
        assert all(ORIG(b, True) == fn(b, True) for b in syn)
        assert all(ORIG(b, False) == fn(b, False) for b in syn)

    def syn_time(fn, reps=100, rounds=5):
        out = []
        for _ in range(rounds):
            gc.disable()
            t0 = time.perf_counter_ns()
            for _ in range(reps):
                for b in syn:
                    fn(b, True)
                for b in syn:
                    b.blocks[0].append(pool[8])
                    b.blocks[0].pop()
            t1 = time.perf_counter_ns()
            gc.enable()
            out.append((t1 - t0) / 1e3 / len(syn))
        return round(statistics.median(out), 5)

    for label, fn in variants + (
            ("cached_cls", CachedKVCacheBlocks.get_block_ids),):
        print("synthetic 8-block", label, "us/64calls", syn_time(fn))


if __name__ == "__main__":
    main()

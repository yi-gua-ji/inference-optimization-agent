"""F-02 C1 targeted unit tests (experiments/analysis/f02-patch-candidates.md
section 3.2), executed against the FROZEN scheduler-patch-001 candidate
source on the server. All offline CPU, no GPU, no profiling.

Run on the server from the project root:
    .venv/bin/python acceptance-runs/c4-08-patch001/test_c1_gnbta.py
"""
import random
import sys
import unittest
from pathlib import Path

ACC = Path(__file__).resolve().parent
PROJECT = ACC.parents[1]
WORKSPACE = sorted(
    (PROJECT / "candidate-workspaces" / "scheduler-patch-001")
    .glob("attempt-*"))[-1]
sys.path.insert(0, str(PROJECT))

# Import vllm from the candidate source FIRST (wheel's native extensions
# reused, same pattern as microbench.scheduler_fixture).
from microbench.scheduler_fixture import _ensure_worktree

_ensure_worktree(str((WORKSPACE / "source").resolve()))

import torch  # noqa: E402
from vllm.utils import cdiv  # noqa: E402
from vllm.v1.core.block_pool import BlockPool  # noqa: E402
from vllm.v1.core.kv_cache_coordinator import (  # noqa: E402
    KVCacheCoordinator, KVCacheCoordinatorNoPrefixCache,
    UnitaryKVCacheCoordinator, HybridKVCacheCoordinator)
from vllm.v1.core.kv_cache_utils import KVCacheBlock  # noqa: E402
from vllm.v1.core.single_type_kv_cache_manager import (  # noqa: E402
    CrossAttentionManager, FullAttentionManager)
from vllm.v1.kv_cache_interface import (  # noqa: E402
    CrossAttentionSpec, FullAttentionSpec)

# The candidate implementation under test: the frozen workspace import of
# KVCacheCoordinator.get_num_blocks_to_allocate.
CANDIDATE_IMPL = KVCacheCoordinator.get_num_blocks_to_allocate


def reference_gnbta(self, request_id, num_tokens, new_computed_blocks,
                    num_encoder_tokens):
    """Verbatim copy of the ORIGINAL (pre-patch) generic implementation
    (kv_cache_coordinator.py:63-76 of the pinned revision)."""
    num_blocks_to_allocate = 0
    for i, manager in enumerate(self.single_type_managers):
        if isinstance(manager, CrossAttentionManager):
            num_blocks_to_allocate += manager.get_num_blocks_to_allocate(
                request_id, num_encoder_tokens, [])
        else:
            num_blocks_to_allocate += manager.get_num_blocks_to_allocate(
                request_id, num_tokens, new_computed_blocks[i])
    return num_blocks_to_allocate


def full_spec(block_size=16):
    return FullAttentionSpec(block_size=block_size, num_kv_heads=1,
                             head_size=64, dtype=torch.float32,
                             use_mla=False)


def cross_spec(block_size=16):
    return CrossAttentionSpec(block_size=block_size, num_kv_heads=1,
                              head_size=64, dtype=torch.float32,
                              use_mla=False)


def make_pool(num_blocks=1024, enable_caching=False):
    return BlockPool(num_blocks, enable_caching, False)


def make_manager(cls, pool, group_id=0):
    spec = cross_spec() if cls is CrossAttentionManager else full_spec()
    return cls(spec, pool, group_id)


def bare_coordinator(cls, managers):
    """A coordinator instance carrying ONLY the state that
    get_num_blocks_to_allocate touches (single_type_managers); __init__
    is skipped so the test does not depend on KVCacheConfig plumbing."""
    obj = cls.__new__(cls)
    obj.single_type_managers = tuple(managers)
    return obj


class SpyCrossManager(CrossAttentionManager):
    """Records the arguments its get_num_blocks_to_allocate receives.
    NOTE: it is a SUBCLASS of CrossAttentionManager, so the generic path
    (isinstance) must still route it through num_encoder_tokens."""

    def __init__(self, calls, pool):
        super().__init__(cross_spec(), pool, 1)
        self.calls = calls

    def get_num_blocks_to_allocate(self, request_id, num_tokens,
                                   new_computed_blocks):
        self.calls.append((request_id, num_tokens,
                           list(new_computed_blocks)))
        return len(new_computed_blocks) + 1  # distinguishable sentinel


class C1FastPathTests(unittest.TestCase):
    """Single-group vs multi-group equivalence, prefix caching on/off,
    boundary inputs (f02 section 3.2 items 1-4)."""

    def _random_cases(self, rng, n=500):
        boundary = [0, 1, 15, 16, 17, 255, 2048, 10 ** 9]
        for _ in range(n):
            num_tokens = rng.choice(boundary) if rng.random() < 0.3 \
                else rng.randint(0, 2048)
            num_encoder_tokens = rng.randint(0, 512)
            width = rng.randint(1, 4)
            yield num_tokens, num_encoder_tokens, width

    def test_01_single_group_equivalence_prefix_caching_off(self):
        rng = random.Random(42)
        pool = make_pool(enable_caching=False)
        manager = make_manager(FullAttentionManager, pool)
        coord = bare_coordinator(UnitaryKVCacheCoordinator, [manager])
        for num_tokens, num_encoder_tokens, width in \
                self._random_cases(rng, 500):
            lst = [pool.blocks[k] for k in range(width)]
            blocks = (lst,)
            got = CANDIDATE_IMPL(coord, "req-1", num_tokens, blocks,
                                 num_encoder_tokens)
            want = reference_gnbta(coord, "req-1", num_tokens, blocks,
                                   num_encoder_tokens)
            self.assertEqual(got, want,
                             f"num_tokens={num_tokens} width={width}")
            # exact closed-form anchor: required cdiv(num_tokens,
            # block_size), minus ALL passed computed blocks, plus the
            # non-null evictable ones (pool.blocks[0] is the null block).
            anchor = cdiv(num_tokens, 16) - len(lst) + \
                sum(not blk.is_null for blk in lst)
            self.assertEqual(got, anchor,
                             f"num_tokens={num_tokens} width={width}")

    def test_02_single_group_equivalence_prefix_caching_on(self):
        rng = random.Random(43)
        pool = make_pool(enable_caching=True)
        manager = make_manager(FullAttentionManager, pool)
        coord = bare_coordinator(UnitaryKVCacheCoordinator, [manager])
        for num_tokens, num_encoder_tokens, width in \
                self._random_cases(rng, 500):
            lst = [pool.blocks[k] for k in range(width)]
            blocks = (lst,)
            got = CANDIDATE_IMPL(coord, "req", num_tokens, blocks,
                                 num_encoder_tokens)
            want = reference_gnbta(coord, "req", num_tokens, blocks,
                                   num_encoder_tokens)
            self.assertEqual(got, want,
                             f"num_tokens={num_tokens} width={width}")

    def test_03_multi_group_sum_full_full(self):
        rng = random.Random(44)
        pool = make_pool(enable_caching=True)
        managers = [make_manager(FullAttentionManager, pool, 0),
                    make_manager(FullAttentionManager, pool, 1)]
        coord = bare_coordinator(HybridKVCacheCoordinator, managers)
        for num_tokens, num_encoder_tokens, width in \
                self._random_cases(rng, 200):
            blocks = tuple(
                [pool.blocks[width * i + j] for j in range(width)]
                for i in range(2))
            got = CANDIDATE_IMPL(coord, "req", num_tokens, blocks,
                                 num_encoder_tokens)
            want = reference_gnbta(coord, "req", num_tokens, blocks,
                                   num_encoder_tokens)
            self.assertEqual(got, want)

    def test_04_multi_group_sum_cross_full(self):
        rng = random.Random(45)
        pool = make_pool(enable_caching=False)
        managers = [make_manager(CrossAttentionManager, pool, 0),
                    make_manager(FullAttentionManager, pool, 1)]
        coord = bare_coordinator(HybridKVCacheCoordinator, managers)
        for num_tokens, num_encoder_tokens, width in \
                self._random_cases(rng, 200):
            blocks = ([], [pool.blocks[j] for j in range(width)])
            got = CANDIDATE_IMPL(coord, "req", num_tokens, blocks,
                                 num_encoder_tokens)
            want = reference_gnbta(coord, "req", num_tokens, blocks,
                                   num_encoder_tokens)
            self.assertEqual(got, want)

    def test_05_cross_attention_branch_routes_encoder_tokens(self):
        pool = make_pool(enable_caching=False)
        calls = []
        spy = SpyCrossManager(calls, pool)
        full = make_manager(FullAttentionManager, pool, 1)
        coord = bare_coordinator(HybridKVCacheCoordinator, [spy, full])
        blocks = ([], [pool.blocks[0]])
        got = CANDIDATE_IMPL(coord, "req-x", 100, blocks, 37)
        want = reference_gnbta(coord, "req-x", 100, blocks, 37)
        self.assertEqual(got, want)
        # BOTH the candidate impl and the reference routed the encoder
        # tokens branch exactly once (never num_tokens=100).
        self.assertEqual(calls, [("req-x", 37, []), ("req-x", 37, [])])

    def test_06_cross_attention_subclass_never_takes_fast_path(self):
        # Even as the ONLY manager, a CrossAttentionManager subclass is
        # routed through the generic path (type() check), preserving the
        # num_encoder_tokens semantics.
        pool = make_pool(enable_caching=False)
        calls = []
        spy = SpyCrossManager(calls, pool)
        coord = bare_coordinator(UnitaryKVCacheCoordinator, [spy])
        got = CANDIDATE_IMPL(coord, "req", 64, ([],), 200)
        self.assertEqual(calls, [("req", 200, [])])
        self.assertEqual(got, 1)
        want = reference_gnbta(coord, "req", 64, ([],), 200)
        self.assertEqual(got, want)

    def test_07_evictable_computed_blocks_counted(self):
        # ref_cnt==0 non-null blocks passed as new_computed_blocks must be
        # counted (single_type get_num_blocks_to_allocate semantics).
        pool = make_pool(enable_caching=True)
        manager = make_manager(FullAttentionManager, pool)
        coord = bare_coordinator(UnitaryKVCacheCoordinator, [manager])
        null_block = pool.null_block
        non_null = [blk for blk in pool.blocks if not blk.is_null][:2]
        self.assertEqual(len(non_null), 2)
        computed = [non_null[0], null_block, non_null[1]]
        got = CANDIDATE_IMPL(coord, "req", 96, (computed,), 0)
        want = reference_gnbta(coord, "req", 96, (computed,), 0)
        self.assertEqual(got, want)
        # cdiv(96,16)=6 required; len(computed)=3 subtracted; 2 of the 3
        # computed blocks are non-null evictable -> 6-3+2 = 5.
        self.assertEqual(got, 5)
        # After a real allocation the invariant still holds.
        num = got
        to_allocate = manager.get_num_blocks_to_allocate(
            "req", 96, [b for b in computed])
        self.assertEqual(to_allocate, num)

    def test_08_boundary_inputs(self):
        pool = make_pool(enable_caching=False)
        manager = make_manager(FullAttentionManager, pool)
        coord = bare_coordinator(UnitaryKVCacheCoordinator, [manager])
        cases = [
            ("zero tokens", 0, ([],)),
            ("one token", 1, ([],)),
            ("no computed blocks", 100, ([],)),
            ("empty list computed", 0, ([],)),
            ("more computed than required", 1,
             ([pool.blocks[5], pool.blocks[6]],)),
        ]
        for label, num_tokens, blocks in cases:
            got = CANDIDATE_IMPL(coord, "req", num_tokens, blocks, 0)
            want = reference_gnbta(coord, "req", num_tokens, blocks, 0)
            self.assertEqual(got, want, label)
        # Empty manager tuple: generic loop returns 0 in both impls.
        empty = bare_coordinator(KVCacheCoordinatorNoPrefixCache, [])
        self.assertEqual(CANDIDATE_IMPL(empty, "req", 10, (), 0), 0)
        self.assertEqual(reference_gnbta(empty, "req", 10, (), 0), 0)
        # A malformed new_computed_blocks tuple (empty, no per-group
        # list) raises IndexError in BOTH impls identically.
        with self.assertRaises(IndexError):
            CANDIDATE_IMPL(coord, "req", 10, (), 0)
        with self.assertRaises(IndexError):
            reference_gnbta(coord, "req", 10, (), 0)

    def test_09_allocation_flow_equivalence(self):
        """End-to-end style: drive the real allocate/save/free flow on TWO
        identical coordinators (candidate impl vs the reference impl bound
        onto the second) and assert identical block-count traces."""

        def drive(coord, rng):
            trace = []
            for step in range(30):
                rid = f"req-{step % 5}"
                if step % 7 == 6 and coord.single_type_managers[0] \
                        .req_to_blocks.get(rid):
                    coord.free(rid)
                    trace.append("freed")
                    continue
                num_tokens = rng.randint(16, 400)
                need = coord.get_num_blocks_to_allocate(
                    rid, num_tokens, ([],), 0)
                coord.allocate_new_blocks(rid, num_tokens, 0)
                trace.append(need)
                trace.append(len(coord.single_type_managers[0]
                                 .req_to_blocks[rid]))
            return trace

        def patched(self, request_id, num_tokens, new_computed_blocks,
                    num_encoder_tokens):
            return reference_gnbta(self, request_id, num_tokens,
                                   new_computed_blocks, num_encoder_tokens)

        coord_a = bare_coordinator(UnitaryKVCacheCoordinator,
                                   [make_manager(FullAttentionManager,
                                                 make_pool(), 0)])
        coord_b = bare_coordinator(UnitaryKVCacheCoordinator,
                                   [make_manager(FullAttentionManager,
                                                 make_pool(), 0)])
        coord_b.get_num_blocks_to_allocate = patched.__get__(coord_b)
        trace_a = drive(coord_a, random.Random(46))
        trace_b = drive(coord_b, random.Random(46))
        self.assertEqual(trace_a, trace_b)


if __name__ == "__main__":
    unittest.main(verbosity=2)

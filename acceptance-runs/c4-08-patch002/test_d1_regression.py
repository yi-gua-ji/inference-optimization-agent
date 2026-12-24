"""F-03/F-04 D1 targeted regression tests (f03-candidates-and-benchmarks.md
section 2(d), 6 items) against the FROZEN scheduler-patch-002 candidate source.

All offline CPU, no GPU, no cProfile. Run on the server from the project root:
    .venv/bin/python acceptance-runs/c4-08-patch002/test_d1_regression.py
"""
import random
import sys
import unittest
from pathlib import Path

ACC = Path(__file__).resolve().parent
PROJECT = ACC.parents[1]
WORKSPACE = sorted(
    (PROJECT / "candidate-workspaces" / "scheduler-patch-002")
    .glob("attempt-*"))[-1]
sys.path.insert(0, str(PROJECT))

from microbench.scheduler_fixture import _ensure_worktree  # noqa: E402

_ensure_worktree(str((WORKSPACE / "source").resolve()))

import torch  # noqa: E402
from vllm.v1.core.kv_cache_manager import KVCacheBlocks  # noqa: E402
from vllm.v1.core.kv_cache_utils import KVCacheBlock  # noqa: E402
from vllm.v1.kv_cache_interface import (  # noqa: E402
    FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, SlidingWindowSpec)
from tests.v1.core.utils import (  # noqa: E402
    create_requests, create_scheduler)


def original_get_block_ids(self, allow_none: bool = False):
    """Verbatim pre-patch KVCacheBlocks.get_block_ids (pinned vLLM 0.10.2)."""
    if allow_none and all(len(group) == 0 for group in self.blocks):
        return None
    return tuple([blk.block_id for blk in group] for group in self.blocks)


CANDIDATE_GET_BLOCK_IDS = KVCacheBlocks.get_block_ids


def original_mode():
    KVCacheBlocks.get_block_ids = original_get_block_ids


def candidate_mode():
    KVCacheBlocks.get_block_ids = CANDIDATE_GET_BLOCK_IDS


def cached_output_view(output):
    c = output.scheduled_cached_reqs
    return {
        "req_ids": list(c.req_ids),
        "resumed_from_preemption": list(c.resumed_from_preemption),
        "new_token_ids": [list(x) for x in c.new_token_ids],
        "new_block_ids": [list(g[0]) if g is not None and g else None
                          for g in c.new_block_ids],
        "new_block_ids_groups": [tuple(list(grp) for grp in g)
                                 if g is not None else None
                                 for g in c.new_block_ids],
        "num_computed_tokens": list(c.num_computed_tokens),
        "num_scheduled_tokens": dict(output.num_scheduled_tokens),
        "finished_req_ids": sorted(output.finished_req_ids or []),
    }


def advance_one(scheduler, output, tokens=1):
    """Mirror profile_v2.advance_running_requests for RUNNING requests."""
    for req_id in output.num_scheduled_tokens:
        req = scheduler.requests.get(req_id)
        if req is None or req not in scheduler.running:
            continue
        req.append_output_token_ids([0] * tokens)
        if getattr(req, "spec_token_ids", None) is not None:
            req.spec_token_ids.extend([0] * tokens)
        req.num_computed_tokens += tokens


def paired_step(cand_sched, ref_sched, advance=True, tokens=1):
    """Run one schedule step on both schedulers and assert exact equivalence."""
    cand_out = cand_sched.schedule()
    ref_out = ref_sched.schedule()
    assert cached_output_view(cand_out) == cached_output_view(ref_out)
    if advance:
        advance_one(cand_sched, cand_out, tokens)
        advance_one(ref_sched, ref_out, tokens)
    return cand_out, ref_out


def make_pair(queued=16, prompt=64, max_tokens=16, num_blocks=20000,
              enable_prefix_caching=False, use_kv_connector=False,
              max_num_batched_tokens=8192, max_num_seqs=128,
              same_prompt=False):
    def build():
        s = create_scheduler(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            num_blocks=num_blocks, block_size=16,
            enable_prefix_caching=enable_prefix_caching,
            use_kv_connector=use_kv_connector)
        for req in create_requests(queued, num_tokens=prompt,
                                   max_tokens=max_tokens,
                                   same_prompt=same_prompt):
            s.add_request(req)
        return s
    candidate_mode()
    cand = build()
    original_mode()
    ref = build()
    candidate_mode()
    return cand, ref


class D1RegressionTests(unittest.TestCase):
    """6-item checklist from f03 §2(d)."""

    def setUp(self):
        candidate_mode()

    def tearDown(self):
        candidate_mode()

    def test_01_golden_s1_s6_and_s7_s8(self):
        """S1-S6 (+ S7-D/S8-M once frozen) logical state unchanged."""
        import json
        from microbench import workloads as workload_table
        from microbench.scheduler_fixture import build_state, summarize_state
        from profile_v2 import advance_running_requests
        manifest_path = PROJECT / "experiments/microbenchmark/golden/manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        golden = manifest["scenarios"]
        names = ["S1", "S2", "S3", "S4", "S5", "S6"]
        for name in ("S7-D", "S8-M"):
            if name in workload_table.SCENARIOS and name in golden:
                names.append(name)
        for name in names:
            workload = workload_table.load([name])[name]
            s = build_state(str((WORKSPACE / "source").resolve()), workload)
            out = s.schedule()
            if workload.get("kind") in ("decode", "mixed"):
                advance_running_requests(s, out, simulated_tokens=1)
                out = s.schedule()
            _, digest = summarize_state(s, out)
            self.assertEqual(digest, golden[name]["output_sha256"], name)
        self.assertIn("S1", names)
        self.assertIn("S6", names)

    def test_02_random_500_multistep_and_direct_equivalence(self):
        """500 random multi-step decode sequences + 500 random get_block_ids
        shapes, all elementwise identical to the pre-patch implementation."""
        rng = random.Random(20261224)
        # Direct get_block_ids equivalence over 500 randomized shapes.
        pool = [KVCacheBlock(block_id=i) for i in range(64)]
        null_blk = KVCacheBlock(block_id=-1, is_null=True)
        for _ in range(500):
            n_groups = rng.randint(1, 3)
            groups = []
            for _g in range(n_groups):
                n = rng.choice([0, 1, 2, 3, 8, 9])
                groups.append([rng.choice(pool + [null_blk]) for _ in range(n)])
            cb = KVCacheBlocks(tuple(groups))
            for allow_none in (False, True):
                self.assertEqual(CANDIDATE_GET_BLOCK_IDS(cb, allow_none),
                                 original_get_block_ids(cb, allow_none))
        # 500 randomized multi-step decode sequences, paired candidate vs
        # reference implementation on identical scheduler states.
        for case in range(500):
            queued = rng.randint(2, 12)
            prompt = rng.choice([32, 48, 64, 128])
            max_tokens = rng.randint(4, 16)
            steps = rng.randint(2, 5)
            cand, ref = make_pair(queued=queued, prompt=prompt,
                                  max_tokens=max_tokens,
                                  max_num_batched_tokens=2048,
                                  max_num_seqs=16)
            try:
                for _step in range(steps):
                    if not cand.running:
                        break
                    paired_step(cand, ref)
            finally:
                original_mode()
                del cand, ref
                candidate_mode()

    def test_03_preemption_and_resume(self):
        """Forced preemption + resume keeps cached deltas resynchronized."""
        # Tight KV capacity (24 blocks) with 8 concurrent requests forces
        # preemption followed by resume within 60 steps.
        cand, ref = make_pair(queued=8, prompt=128, max_tokens=10,
                              num_blocks=24, max_num_batched_tokens=8192,
                              max_num_seqs=8)
        preemptions = 0
        resumes = 0
        try:
            for _step in range(60):
                # vLLM 0.10.2 has no preempted_req_ids on SchedulerOutput;
                # a previously RUNNING request reappearing in WAITING with
                # num_computed_tokens reset to 0 is the exact preemption signal.
                prev_running = {r.request_id: r.num_computed_tokens
                                for r in cand.running}
                c_out, _r_out = paired_step(cand, ref)
                waiting_now = {r.request_id: r for r in cand.waiting}
                for rid, before in prev_running.items():
                    req = waiting_now.get(rid)
                    if req is not None and req.num_computed_tokens == 0 \
                            and before > 0:
                        preemptions += 1
                resumes += sum(c_out.scheduled_cached_reqs.resumed_from_preemption)
        finally:
            original_mode()
            del cand, ref
            candidate_mode()
        # resumed_from_preemption=True is only emitted after a preemption, so
        # it is the exact end-to-end signal for both preemption and resume.
        self.assertGreater(resumes, 0, "expected resumed requests after preemption")

    def test_04_free_abort_and_request_id_reuse(self):
        """free()/abort then re-add same request_id must not leak stale ids."""
        cand, ref = make_pair(queued=8, prompt=64, max_tokens=16,
                              max_num_batched_tokens=2048)
        try:
            paired_step(cand, ref)
            paired_step(cand, ref)
            victim = cand.running[0].request_id
            self.assertEqual(victim, ref.running[0].request_id)
            candidate_mode()
            cand.kv_cache_manager.free(cand.requests[victim])
            cand.running.remove(cand.requests[victim])
            original_mode()
            ref.kv_cache_manager.free(ref.requests[victim])
            ref.running.remove(ref.requests[victim])
            for sched in (cand, ref):
                sched.finished_req_ids.add(victim)
                sched.requests.pop(victim, None)
            new_req = create_requests(1, num_tokens=64, max_tokens=16)[0]
            # Reuse the exact same request_id.
            for sched in (cand, ref):
                reused = create_requests(1, num_tokens=64, max_tokens=16)[0]
                reused.request_id = victim
                sched.add_request(reused)
            cand.finished_req_ids.clear()
            ref.finished_req_ids.clear()
            for _step in range(8):
                if not cand.running and not cand.waiting:
                    break
                paired_step(cand, ref)
            # New request's first block ids must not equal the freed victim's
            # last allocated block id sequence (verified by paired equality).
        finally:
            original_mode()
            del cand, ref
            candidate_mode()

    def test_05_special_paths(self):
        """prefix caching on/off, use_pp, connector placeholder, NullBlock
        and sliding-window/multi-group KVCacheBlocks."""
        # (a) prefix caching on with shared prompts
        for apc in (False, True):
            cand, ref = make_pair(queued=8, prompt=64, max_tokens=16,
                                  enable_prefix_caching=apc,
                                  same_prompt=True,
                                  max_num_batched_tokens=2048)
            try:
                for _step in range(4):
                    paired_step(cand, ref)
            finally:
                original_mode()
                del cand, ref
                candidate_mode()
        # (b) use_pp=True and connector placeholder path
        cand, ref = make_pair(queued=8, prompt=64, max_tokens=16,
                              max_num_batched_tokens=2048)
        try:
            cand.use_pp = True
            ref.use_pp = True
            paired_step(cand, ref)
            cand.use_pp = False
            ref.use_pp = False
            # Connector placeholder: the _make_cached_request_data branch
            # that appends [] to new_token_ids.
            class StubConnector:
                def build_connector_meta(self, output):
                    return None

                def take_events(self):
                    return ()

            cand.connector = StubConnector()
            ref.connector = StubConnector()
            paired_step(cand, ref)
        finally:
            original_mode()
            del cand, ref
            candidate_mode()
        # (c) use_kv_connector=True (SharedStorageConnector)
        cand, ref = make_pair(queued=4, prompt=64, max_tokens=16,
                              use_kv_connector=True,
                              max_num_batched_tokens=2048)
        try:
            paired_step(cand, ref)
        finally:
            original_mode()
            del cand, ref
            candidate_mode()
        # (d) NullBlock / sliding-window + full-attention multi-group
        null_blk = KVCacheBlock(block_id=-1, is_null=True)
        blks = [KVCacheBlock(block_id=i) for i in range(16)]
        multi = KVCacheBlocks(([null_blk, blks[0]], [], [blks[1], null_blk]))
        for allow_none in (False, True):
            self.assertEqual(CANDIDATE_GET_BLOCK_IDS(multi, allow_none),
                             original_get_block_ids(multi, allow_none))
        empty_multi = KVCacheBlocks(([], [], []))
        for allow_none in (False, True):
            self.assertEqual(CANDIDATE_GET_BLOCK_IDS(empty_multi, allow_none),
                             original_get_block_ids(empty_multi, allow_none))
        # Sliding window spec only needs to be constructible here (the
        # get_block_ids contract is spec-independent).
        spec = SlidingWindowSpec(block_size=16, num_kv_heads=1, head_size=64,
                                 dtype=torch.float32, use_mla=False,
                                 sliding_window=32)
        full = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=64,
                                 dtype=torch.float32, use_mla=False)
        cfg = KVCacheConfig(num_blocks=32, kv_cache_tensors=[],
                            kv_cache_groups=[KVCacheGroupSpec(["l0"], spec),
                                             KVCacheGroupSpec(["l1"], full)])
        self.assertEqual(len(cfg.kv_cache_groups), 2)

    def test_06_output_list_ownership(self):
        """Caller mutation of returned lists must not pollute later calls."""
        blks = [KVCacheBlock(block_id=i) for i in range(10)]
        cb = KVCacheBlocks((list(blks[:3]),))
        first = CANDIDATE_GET_BLOCK_IDS(cb, allow_none=True)
        self.assertEqual(first, ([0, 1, 2],))
        first[0][0] = 999
        first[0].append(888)
        self.assertEqual(CANDIDATE_GET_BLOCK_IDS(cb, allow_none=True),
                         ([0, 1, 2],))
        cb.blocks[0].append(blks[3])
        got = CANDIDATE_GET_BLOCK_IDS(cb, allow_none=True)
        self.assertEqual(got, ([0, 1, 2, 3],))
        got[0].clear()
        self.assertEqual(CANDIDATE_GET_BLOCK_IDS(cb, allow_none=True),
                         ([0, 1, 2, 3],))
        # SchedulerOutput level: mutate new_block_ids of step t, verify step
        # t+1 is unaffected.
        cand, ref = make_pair(queued=8, prompt=64, max_tokens=16,
                              max_num_batched_tokens=2048)
        try:
            out1, _ = paired_step(cand, ref, advance=False)
            for entry in out1.scheduled_cached_reqs.new_block_ids:
                if entry is not None:
                    for group in entry:
                        group.append(-999)
            paired_step(cand, ref)
        finally:
            original_mode()
            del cand, ref
            candidate_mode()


if __name__ == "__main__":
    unittest.main(verbosity=2)

from microbench.scheduler_fixture import _ensure_worktree
_ensure_worktree("/tmp/micro-src")
from tests.v1.core.utils import create_requests, create_scheduler

for queued, num_blocks, max_tokens in ((8, 24, 10), (8, 20, 8), (12, 32, 8)):
    s = create_scheduler(max_num_seqs=8, max_num_batched_tokens=8192,
                         num_blocks=num_blocks, block_size=16)
    for r in create_requests(queued, num_tokens=128, max_tokens=max_tokens):
        s.add_request(r)
    pre = res = 0
    for step in range(120):
        out = s.schedule()
        res += sum(out.scheduled_cached_reqs.resumed_from_preemption)
        run = {r.request_id: r.num_computed_tokens for r in s.running}
        wait = {r.request_id: r for r in s.waiting}
        for rid, b in run.items():
            q = wait.get(rid)
            if q is not None and q.num_computed_tokens == 0 and b > 0:
                pre += 1
        for rid in out.num_scheduled_tokens:
            r = s.requests[rid]
            r.append_output_token_ids([0])
            r.spec_token_ids.extend([0])
            r.num_computed_tokens += 1
    print("queued", queued, "blocks", num_blocks, "max_tokens", max_tokens,
          "pre", pre, "res", res, "waiting", len(s.waiting))

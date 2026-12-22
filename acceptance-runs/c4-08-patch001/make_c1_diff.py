"""F-02 C1: generate the real unified diff for the kv_cache_coordinator
single-group fast path from the pinned source tree (f02 §3.1 draft).

Read-only against /tmp/micro-src; writes the diff into the acceptance
run dir. Run on the server:
    python3 acceptance-runs/c4-08-patch001/make_c1_diff.py
"""
import difflib
import hashlib
import sys
from pathlib import Path

SRC = Path("/tmp/micro-src/vllm/v1/core/kv_cache_coordinator.py")
OUT = Path(__file__).resolve().parent / "c1-coordinator-fastpath.diff"

ANCHOR = """        num_blocks_to_allocate = 0
        for i, manager in enumerate(self.single_type_managers):
            if isinstance(manager, CrossAttentionManager):
                # For cross-attention, we issue a single static allocation
                # of blocks based on the number of encoder input tokens.
                num_blocks_to_allocate += manager.get_num_blocks_to_allocate(
                    request_id, num_encoder_tokens, [])
            else:
                num_blocks_to_allocate += manager.get_num_blocks_to_allocate(
                    request_id, num_tokens, new_computed_blocks[i])
        return num_blocks_to_allocate
"""

REPLACEMENT = """        # Fast path: single full-attention group. Avoids the per-group
        # loop, the abc __instancecheck__ overhead and one Python frame
        # per call (F-02 C1, experiments/analysis/f02-patch-candidates.md
        # 3.1). The MRO membership test routes CrossAttentionManager
        # SUBCLASSES to the generic path exactly like the original
        # isinstance() did (unlike an exact type() check, which would
        # wrongly take cross-attention subclasses down this fast path).
        managers = self.single_type_managers
        if len(managers) == 1:
            manager = managers[0]
            if CrossAttentionManager not in type(manager).__mro__:
                return manager.get_num_blocks_to_allocate(
                    request_id, num_tokens, new_computed_blocks[0])
        # Generic path: original semantics for multi-group and
        # cross-attention coordinators.
        num_blocks_to_allocate = 0
        for i, manager in enumerate(managers):
            if isinstance(manager, CrossAttentionManager):
                # For cross-attention, we issue a single static allocation
                # of blocks based on the number of encoder input tokens.
                num_blocks_to_allocate += manager.get_num_blocks_to_allocate(
                    request_id, num_encoder_tokens, [])
            else:
                num_blocks_to_allocate += manager.get_num_blocks_to_allocate(
                    request_id, num_tokens, new_computed_blocks[i])
        return num_blocks_to_allocate
"""

REL = "vllm/v1/core/kv_cache_coordinator.py"


def main():
    text = SRC.read_text(encoding="utf-8")
    if text.count(ANCHOR) != 1:
        raise SystemExit(f"anchor found {text.count(ANCHOR)} times in {SRC} "
                         "- refusing to patch")
    patched = text.replace(ANCHOR, REPLACEMENT, 1)
    # sanity: patched file must compile
    compile(patched, str(SRC), "exec")
    diff = "".join(difflib.unified_diff(
        text.splitlines(keepends=True),
        patched.splitlines(keepends=True),
        fromfile="a/" + REL, tofile="b/" + REL))
    if not diff.endswith("\n"):
        diff += "\n"
    OUT.write_text(diff, encoding="utf-8")
    print("base_sha256     ", hashlib.sha256(text.encode()).hexdigest())
    print("patched_sha256  ", hashlib.sha256(patched.encode()).hexdigest())
    print("diff_sha256     ", hashlib.sha256(diff.encode()).hexdigest())
    print("diff_bytes      ", len(diff.encode()))
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())

"""Commit C4-01/02: unified acceptance protocol.

Defines the frozen eight optimization states, the three-dimensional result
space kept from C-1, and the CandidateManifest that binds every piece of
acceptance evidence to ONE candidate source version. Evidence produced
under a different manifest identity is INCONCLUSIVE by construction.
"""
from dataclasses import dataclass, field
import hashlib
import json

# The eight frozen optimization states (项目书 C-4).
OPTIMIZATION_STATES = frozenset({
    "SUCCESS", "BUILD_FAILURE", "UNIT_TEST_FAILURE",
    "CORRECTNESS_FAILURE", "MICROBENCHMARK_WIN_NO_E2E_GAIN",
    "PERFORMANCE_REGRESSION", "PERFORMANCE_TRADEOFF", "INCONCLUSIVE"})

# Three-dimensional status kept from C-1: an agent that detects a
# regression and rolls back executes a controlled recovery - recorded as
# {"execution_status": "rolled_back", "evaluation_status": "passed",
#  "optimization_status": "performance_regression"}.


@dataclass
class CandidateManifest:
    """Identity of ONE candidate source version. Every acceptance artifact
    must reference the same manifest; hash mismatches invalidate evidence."""
    candidate_id: str
    base_commit: str
    patch_sha256: str
    source_sha256: str
    environment_sha256: str
    attempt: int = 1

    def identity_sha256(self):
        payload = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self):
        return {"candidate_id": self.candidate_id,
                "base_commit": self.base_commit,
                "patch_sha256": self.patch_sha256,
                "source_sha256": self.source_sha256,
                "environment_sha256": self.environment_sha256,
                "attempt": self.attempt}


def evidence_matches_candidate(evidence, manifest):
    """True when the evidence records the SAME candidate identity (and the
    same attempt - a retried candidate cannot inherit earlier evidence)."""
    recorded = evidence.get("candidate") or {}
    return (recorded == manifest.to_dict()
            and evidence.get("attempt") == manifest.attempt)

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
    must reference the same manifest; hash mismatches invalidate evidence.

    Optional C4-07 fields (None = unset, e.g. manifests built by the older
    pipeline): when set they are included in to_dict()/identity_sha256(),
    when None they are omitted so legacy identities stay byte-identical."""
    candidate_id: str
    base_commit: str
    patch_sha256: str
    source_sha256: str
    environment_sha256: str
    attempt: int = 1
    # C4-07 candidate-workspace extensions (all optional):
    candidate_type: str = None          # "baseline" | "candidate"
    base_source_sha256: str = None      # pre-patch scheduler source hash
    modified_files: list = None         # repo-relative paths changed
    resulting_source_sha256: str = None # post-patch scheduler source hash
    workspace_path: str = None          # frozen candidate workspace dir
    frozen: bool = None                 # workspace write-protected marker
    modified_files_sha256: dict = None  # post-patch SHA-256 per modified file

    # Extra optional keys carried in manifest.json but not part of the
    # identity payload (informational only).
    EXTRA_JSON_KEYS = ("patch_spec", "created_utc", "base_worktree")

    def identity_sha256(self):
        payload = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self):
        payload = {"candidate_id": self.candidate_id,
                   "base_commit": self.base_commit,
                   "patch_sha256": self.patch_sha256,
                   "source_sha256": self.source_sha256,
                   "environment_sha256": self.environment_sha256,
                   "attempt": self.attempt}
        for key in ("candidate_type", "base_source_sha256", "modified_files",
                    "resulting_source_sha256", "workspace_path", "frozen",
                    "modified_files_sha256"):
            value = getattr(self, key)
            if value is not None:
                payload[key] = value
        return payload


def evidence_matches_candidate(evidence, manifest):
    """True when the evidence records the SAME candidate identity (and the
    same attempt - a retried candidate cannot inherit earlier evidence)."""
    recorded = evidence.get("candidate") or {}
    return (recorded == manifest.to_dict()
            and evidence.get("attempt") == manifest.attempt)

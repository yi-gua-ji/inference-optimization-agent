"""Evidence reference validation. A reference is acceptable only if it
resolves to a real file in the repository or to an experience id that really
exists in the experience store."""
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STORE = ROOT / "data" / "memory" / "experiences.sqlite3"
EXP_ID_RE = re.compile(r"exp_\d+")
RELEVANT_ROOTS = ("experiments/", "runs/", "agent-runs/")


def exp_id_exists(experience_id, store_path=None):
    path = Path(store_path) if store_path else DEFAULT_STORE
    if not path.is_file():
        return False, "experience store unavailable"
    connection = None
    try:
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        row = connection.execute(
            "SELECT 1 FROM experiences WHERE experience_id = ?",
            (experience_id,)).fetchone()
        return row is not None, None
    except sqlite3.Error as exc:
        return False, f"experience store unreadable: {exc}"
    finally:
        if connection is not None:
            connection.close()


def ref_resolves(ref, store_path=None):
    """Return (ok, reason). Paths must exist AND sit in an accepted evidence
    location (experiments/, runs/, agent-runs/); exp ids must exist in the
    store. Root-level files like .gitignore are not experiment evidence."""
    if not isinstance(ref, str) or not ref.strip():
        return False, "empty reference"
    ref = ref.strip()
    if EXP_ID_RE.fullmatch(ref):
        ok, reason = exp_id_exists(ref, store_path)
        if not ok:
            return False, reason or f"experience id {ref} does not exist"
        return True, None
    normalized = ref.replace("\\", "/")
    if not normalized.startswith(RELEVANT_ROOTS):
        return False, f"not an accepted evidence location: {ref}"
    if (ROOT / ref).resolve().is_file():
        return True, None
    return False, f"evidence path does not exist: {ref}"


def refs_resolve(refs, store_path=None):
    """Return (ok, [reasons]). Empty reference lists fail: a verdict without
    evidence is not acceptable."""
    reasons = []
    if not refs or not isinstance(refs, list):
        return False, ["no evidence references provided"]
    for ref in refs:
        ok, reason = ref_resolves(ref, store_path)
        if not ok:
            reasons.append(reason)
    return not reasons, reasons

"""C4-07.5 P0-3: in-process scheduler identity evidence for vllm serve.

Loaded automatically into EVERY Python process launched by the serving
wrapper (`vllm` first on PATH) via PYTHONPATH pointing to this directory:
the API server process AND every EngineCore child. Each process records the
REAL scheduler module it imported (resolve path + SHA-256) into
$IOA_IDENTITY_PROBE_DIR/probe-<pid>.json before serving begins.

When $IOA_CANDIDATE_SOURCE is set, the candidate's pure-Python source is
placed first on sys.path via the established _ensure_worktree mechanism,
while wheel native extensions (.so) and generated _version.py are reused
(no public vllm environment modification).
"""
import hashlib
import importlib
import json
import os
from pathlib import Path

ROOT = Path("/home/ycg/experiments/inference-optimization-agent")
CAND = os.environ.get("IOA_CANDIDATE_SOURCE") or ""
PROBE_DIR = os.environ.get("IOA_IDENTITY_PROBE_DIR")
if PROBE_DIR:
    try:
        if CAND:
            if str(ROOT) not in __import__("sys").path:
                __import__("sys").path.insert(0, str(ROOT))
            from microbench.scheduler_fixture import _ensure_worktree
            _ensure_worktree(str(Path(CAND).resolve()))

        vllm = importlib.import_module("vllm")
        sched = importlib.import_module("vllm.v1.core.sched.scheduler")
        p = Path(sched.__file__).resolve()
        probe = {
            "pid": os.getpid(),
            "ppid": os.getppid(),
            "sys_executable": os.sys.executable,
            "role": os.environ.get("IOA_IDENTITY_ROLE", "serving_process"),
            "arm": os.environ.get("IOA_ARM", ""),
            "run_id": os.environ.get("IOA_RUN_ID", ""),
            "candidate_source_env": CAND,
            "vllm_file": str(Path(vllm.__file__).resolve()),
            "vllm_version": getattr(vllm, "__version__", None),
            "scheduler_file": str(p),
            "scheduler_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        out = Path(PROBE_DIR)
        out.mkdir(parents=True, exist_ok=True)
        (out / ("probe-%d.json" % os.getpid())).write_text(
            json.dumps(probe, indent=2, allow_nan=False) + "\n",
            encoding="utf-8")
    except Exception as exc:  # never crash the server because of a probe
        out = Path(PROBE_DIR)
        out.mkdir(parents=True, exist_ok=True)
        (out / ("probe-error-%d.json" % os.getpid())).write_text(
            json.dumps({"pid": os.getpid(),
                        "error": "%s: %s" % (type(exc).__name__, exc)},
                       indent=2) + "\n", encoding="utf-8")

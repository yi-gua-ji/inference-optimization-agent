"""C4-08 C1: identity probe for vllm serve / EngineCore.

Loaded into EVERY Python process launched by the serving wrapper via
PYTHONPATH. Records the REAL scheduler module AND extra modules named in
IOA_EXTRA_MODULES (C1 modifies kv_cache_coordinator.py, not scheduler.py),
each with resolve path + SHA-256, before serving begins.
"""
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

ROOT = Path("/home/ycg/experiments/inference-optimization-agent")
CAND = os.environ.get("IOA_CANDIDATE_SOURCE") or ""
PROBE_DIR = os.environ.get("IOA_IDENTITY_PROBE_DIR")
if PROBE_DIR:
    try:
        if CAND:
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from microbench.scheduler_fixture import _ensure_worktree
            _ensure_worktree(str(Path(CAND).resolve()))

        vllm = importlib.import_module("vllm")
        sched = importlib.import_module("vllm.v1.core.sched.scheduler")
        p = Path(sched.__file__).resolve()
        probe = {
            "pid": os.getpid(),
            "ppid": os.getppid(),
            "sys_executable": sys.executable,
            "role": os.environ.get("IOA_IDENTITY_ROLE", "serving_process"),
            "arm": os.environ.get("IOA_ARM", ""),
            "run_id": os.environ.get("IOA_RUN_ID", ""),
            "candidate_source_env": CAND,
            "vllm_file": str(Path(vllm.__file__).resolve()),
            "vllm_version": getattr(vllm, "__version__", None),
            "scheduler_file": str(p),
            "scheduler_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "extra_modules": {},
        }
        for mod_name in os.environ.get("IOA_EXTRA_MODULES", "").split(","):
            mod_name = mod_name.strip()
            if not mod_name:
                continue
            try:
                mod = importlib.import_module(mod_name)
                mp = Path(mod.__file__).resolve()
                probe["extra_modules"][mod_name] = {
                    "file": str(mp),
                    "sha256": hashlib.sha256(mp.read_bytes()).hexdigest(),
                }
            except Exception as mexc:
                probe["extra_modules"][mod_name] = {"error": str(mexc)}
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

import subprocess

sp = subprocess
py = '''"""C4-07 candidate loading verification (server-side)."""
import json
import sys

sys.path.insert(0, ".")
from evaluation.candidate_loader import assert_candidate_loaded
from evaluation.candidate_workspace import load_manifest


def latest_attempt(workspace):
    import glob
    return sorted(glob.glob(workspace + "/attempt-*"))[-1]


def probe(cand):
    ws = latest_attempt("candidate-workspaces/" + cand)
    manifest = load_manifest(ws + "/manifest.json")
    p = assert_candidate_loaded(ws, manifest, "verify-" + cand)
    print("IDENTITY-OK", cand, "scheduler_sha256=",
          p["scheduler_sha256"][:16], "loaded_from=",
          p["scheduler_file"])


def mismatch(cand_a, cand_b):
    ma = load_manifest(latest_attempt(
        "candidate-workspaces/" + cand_a) + "/manifest.json")
    try:
        assert_candidate_loaded(latest_attempt(
            "candidate-workspaces/" + cand_b), ma, "mismatch")
        print("ERROR: mismatch NOT detected")
        sys.exit(1)
    except Exception as exc:
        print("REJECTED-AS-EXPECTED:", type(exc).__name__)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "probe":
        probe(sys.argv[2])
    elif mode == "mismatch":
        mismatch(sys.argv[2], sys.argv[3])
'''
w = sp.run(["ssh", "-o", "BatchMode=yes", "chunge",
            "cat > ~/experiments/inference-optimization-agent/"
            "scripts/candidate_smoke.py"], input=py, text=True, timeout=60,
           capture_output=True)
q5 = '''#!/bin/bash
exec 9>/tmp/weekend-gpu.lock
flock 9
set -u
ROOT=~/experiments/inference-optimization-agent
CAMP=weekend-runs/weekend-20261218
cd $ROOT
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures PYTHONHASHSEED=42
T=$CAMP/tasks
date -Is > $CAMP/queue5_started_at
run_task() {
  local name=$1; shift
  local marker=$T/$name.exit
  [[ -f $marker && $(cat $marker) == "0" ]] && { echo "$(date -Is) SKIP $name" >> $CAMP/events.jsonl; return 0; }
  echo "$(date -Is) START $name" >> $CAMP/events.jsonl
  bash -c "$@" > $CAMP/logs/$name.log 2>&1
  echo $? > $marker
  echo "$(date -Is) END $name exit=$(cat $marker)" >> $CAMP/events.jsonl
  return 0
}
run_task cand_create "python3 -c 'from evaluation.candidate_workspace import create_candidate; m1=create_candidate(\\\"baseline\\\", \\\"baseline\\\"); m2=create_candidate(\\\"noop\\\", \\\"candidate\\\", patch_spec={\\\"noop_marker\\\": True}); m3=create_candidate(\\\"spin-111us\\\", \\\"candidate\\\", patch_spec={\\\"inject_spin_us\\\": 111}); print(m1.identity_sha256(), m2.identity_sha256(), m3.identity_sha256())'"
run_task load_probe_baseline "python3 scripts/candidate_smoke.py probe baseline"
run_task load_probe_noop "python3 scripts/candidate_smoke.py probe noop"
run_task load_probe_spin111 "python3 scripts/candidate_smoke.py probe spin-111us"
run_task mismatch_reject "python3 scripts/candidate_smoke.py mismatch spin-111us noop"
echo "$(date -Is) QUEUE5 COMPLETE" >> $CAMP/events.jsonl
echo QUEUE5 COMPLETE
'''
sp.run(["ssh", "-o", "BatchMode=yes", "chunge",
        "cat > ~/experiments/inference-optimization-agent/scripts/gpu_queue5.sh && "
        "sed -i 's/\\r$//' ~/experiments/inference-optimization-agent/"
        "scripts/{candidate_smoke.py,gpu_queue5.sh} && bash -n "
        "~/experiments/inference-optimization-agent/scripts/gpu_queue5.sh && "
        "echo WRITTEN"], input=q5, text=True, timeout=60, capture_output=True)
launch = sp.run(["ssh", "-o", "BatchMode=yes", "chunge",
                 "cd ~/experiments/inference-optimization-agent && "
                 "rm -f weekend-runs/weekend-20261218/tasks/"
                 "{cand_*,load_probe_*,mismatch_reject}.exit && "
                 "setsid nohup bash scripts/gpu_queue5.sh > /dev/null 2>&1 "
                 "< /dev/null & sleep 1; echo ok"],
                capture_output=True, text=True, timeout=45)
print(launch.stdout.strip() or "(timeout)")

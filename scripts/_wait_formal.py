import subprocess
import time

# Server-side wait for the formal verdict, then print key results.
cmd = ("cd ~/experiments/inference-optimization-agent && "
       "V=acceptance-runs/c4-07-noop-formal-v1/verdict.json; "
       "for i in $(seq 1 200); do [ -f $V ] && break; sleep 60; done; "
       "echo ===EVENTS; tail -12 acceptance-runs/c4-07-noop-formal-v1/"
       "events.jsonl; echo ===VERDICT; cat $V 2>/dev/null | head -40; "
       "echo ===REPORT; grep -E 'verdict|Optimization|Reason|L3|L4' "
       "acceptance-runs/c4-07-noop-formal-v1/REPORT.md 2>/dev/null | head -25")
out = subprocess.run(["ssh", "-o", "BatchMode=yes", "chunge", cmd],
                     capture_output=True, text=True, timeout=12600)
print(out.stdout)

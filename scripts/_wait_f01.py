import subprocess

cmd = ("cd ~/experiments/inference-optimization-agent && "
       "B=experiments/profiling-v2; "
       "for i in $(seq 1 240); do "
       "grep -q 'F01 PROFILING COMPLETE' $B/events.jsonl 2>/dev/null && break; "
       "sleep 60; done; "
       "echo ===F01-EVENTS; tail -12 $B/events.jsonl; "
       "echo ===SUMMARY; cat $B/summary.json 2>/dev/null | head -40; "
       "echo ===HOTSPOTS; cat $B/HOTSPOTS.md 2>/dev/null | head -50")
out = subprocess.run(["ssh", "-o", "BatchMode=yes", "chunge", cmd],
                     capture_output=True, text=True, timeout=15000)
print(out.stdout)

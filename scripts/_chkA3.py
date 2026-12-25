import subprocess

out = subprocess.run(["ssh", "-o", "BatchMode=yes", "chunge",
                      "cd ~/experiments/inference-optimization-agent && "
                      "sleep 180; tail -12 weekend-runs/weekend-20261218/"
                      "events.jsonl; echo ---; tail -2 "
                      "weekend-runs/weekend-20261218/logs/"
                      "load_probe_baseline.log 2>/dev/null"],
                     capture_output=True, text=True, timeout=260)
print(out.stdout)

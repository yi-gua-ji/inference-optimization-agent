import subprocess

cmd = ("cd ~/experiments/inference-optimization-agent && source .venv/bin/activate && "
       "for i in $(seq 1 90); do grep -q 'C FIXED4' c4-05c.log && break; sleep 60; done; "
       "grep 'C FIXED4' c4-05c.log; date; "
       "for us in 7 37 111; do d=$(ls -d experiments/microbenchmark/campaigns/c4-05c-??????-$us 2>/dev/null | tail -1); "
       "echo \"== $d\"; "
       "python3 -m microbench.pair_deltas --campaign $d --pairs 3 2>&1 | tail -7; done")
out = subprocess.run(["ssh", "-o", "BatchMode=yes", "chunge", cmd],
                     capture_output=True, text=True, timeout=5700)
print(out.stdout)
print("ERR:", out.stderr[-300:] if out.returncode else "")

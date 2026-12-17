import subprocess
import time


def ssh(cmd, timeout=90):
    out = subprocess.run(["ssh", "-o", "BatchMode=yes", "chunge", cmd],
                         capture_output=True, text=True, timeout=timeout)
    return out.stdout.strip()


for round_num in range(3):
    count = ssh("pgrep -f 'benchmark_scheduler|rerun_c3.sh' | wc -l")
    if count == "0":
        break
    ssh("pkill -9 -f benchmark_scheduler; pkill -9 -f rerun_c3.sh; sleep 2")
    time.sleep(3)
print("after kill rounds:", ssh(
    "pgrep -f 'benchmark_scheduler|rerun_c3.sh' | wc -l"))
time.sleep(10)
print("still zero after settle:", ssh(
    "pgrep -f 'benchmark_scheduler|rerun_c3.sh' | wc -l"))
print(ssh("cd ~/experiments/inference-optimization-agent && "
          "rm -rf experiments/microbenchmark/campaigns/c4-05c-7 "
          "experiments/microbenchmark/campaigns/c4-05c-37 "
          "experiments/microbenchmark/campaigns/c4-05c-111 && echo CLEAN"))

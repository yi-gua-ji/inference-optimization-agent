"""Pre-flight identity/topology/load record before L3 and L4.

Checks /sys CPU topology, the SMT sibling of CPU 8, current load and GPU
state, so the formal CPU-pinned / GPU runs can be audited against the machine
state at launch time.
"""
import json
import os
import time
from pathlib import Path

ROOT = Path("/home/ycg/experiments/inference-optimization-agent")
ACC = ROOT / "acceptance-runs" / "c4-07-noop-formal-v1"


def read(path):
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except Exception as exc:  # noqa: BLE001
        return "unavailable: %s" % exc


def sh(cmd):
    import subprocess
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return "unavailable: %s" % exc


def cpu_topology(cpu):
    base = "/sys/devices/system/cpu/cpu%d/topology" % cpu
    return {
        "physical_package_id": read(base + "/physical_package_id"),
        "core_id": read(base + "/core_id"),
        "thread_siblings_list": read(base + "/thread_siblings_list"),
        "core_siblings_list": read(base + "/core_siblings_list"),
        "proc_stat_line": next((line for line in read("/proc/stat").splitlines()
                                if line.startswith("cpu%d " % cpu)), None),
    }


def main():
    out = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu_online": read("/sys/devices/system/cpu/online"),
        "cpu_present": read("/sys/devices/system/cpu/present"),
        "cpu8": cpu_topology(8),
        "cpu9": cpu_topology(9),
        "smt_siblings_of_cpu8": read(
            "/sys/devices/system/cpu/cpu8/topology/thread_siblings_list"),
        "loadavg": read("/proc/loadavg"),
        "uptime": sh("uptime"),
        "gpu": sh("nvidia-smi --query-gpu=index,name,memory.used,memory.total,"
                  "utilization.gpu,temperature.gpu --format=csv,noheader"),
        "gpu_compute_procs": sh("nvidia-smi --query-compute-apps=pid,used_memory "
                                "--format=csv,noheader"),
        "notes": "CPU 8 pinned for all L3 batches; SMT sibling状态与负载已记录，"
                 "如 sibling 有负载需在解释中考虑。",
    }
    ACC.mkdir(parents=True, exist_ok=True)
    (ACC / "preflight.json").write_text(
        json.dumps(out, indent=2, allow_nan=False, default=str) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "cpu8_siblings": out["smt_siblings_of_cpu8"],
        "loadavg": out["loadavg"],
        "gpu": out["gpu"],
    }, indent=2))


if __name__ == "__main__":
    main()

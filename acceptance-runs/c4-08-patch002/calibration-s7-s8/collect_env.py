#!/usr/bin/env python3
"""Collect CPU affinity, governor, loadavg and SMT sibling state for an arm.

Runs on the server under the same `taskset -c 8` affinity as the benchmark
process. Pure stdlib; never modifies system state.
"""
import argparse
import json
import os
import platform
import time
from datetime import datetime
from pathlib import Path


def read_text(path, default=""):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return default


def parse_cpu_list(text):
    cpus = []
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))


def pid_on_cpu(pid):
    """Return (last_cpu, command) from /proc/<pid>/stat, or (None, None)."""
    raw = read_text(f"/proc/{pid}/stat")
    if not raw:
        return None, None
    try:
        after_comm = raw.rpartition(")")[2].split()
        # field 39 overall -> index 38 after comm (state is field 3 -> index 0)
        last_cpu = int(after_comm[36])
        comm = raw[raw.find("(") + 1:raw.rfind(")")]
        return last_cpu, comm
    except (IndexError, ValueError):
        return None, None


def pinned_cpus(pid):
    out = ""
    try:
        import subprocess
        proc = subprocess.run(["taskset", "-pc", str(pid)],
                              capture_output=True, text=True, timeout=2)
        out = proc.stdout.strip()
    except (OSError, ValueError):
        return []
    if "current affinity list:" not in out:
        return []
    return parse_cpu_list(out.split("current affinity list:", 1)[1])


def smt_status(target_cpu):
    siblings = parse_cpu_list(read_text(
        f"/sys/devices/system/cpu/cpu{target_cpu}/topology/thread_siblings_list"))
    pids = [int(p) for p in os.listdir("/proc") if p.isdigit()]
    sibling_pids = {c: [] for c in siblings}
    proc_stat = {}
    for pid in pids:
        last_cpu, comm = pid_on_cpu(pid)
        if last_cpu is None:
            continue
        if last_cpu in sibling_pids:
            pin = pinned_cpus(pid)
            pinned = [c for c in siblings if c in pin]
            sibling_pids[last_cpu].append({
                "pid": pid,
                "comm": comm[:64],
                "last_cpu": last_cpu,
                "pinned_to_sibling": pinned,
            })
    result = []
    for cpu in siblings:
        raw_stat = read_text("/proc/stat")
        line = next((ln for ln in raw_stat.splitlines()
                     if ln.startswith(f"cpu{cpu} ")), "")
        fields = line.split()[1:] if line else []
        result.append({
            "cpu": cpu,
            "is_target": cpu == target_cpu,
            "last_executed_processes": sibling_pids[cpu],
            "last_executed_nonidle_count": len(sibling_pids[cpu]),
            "pinned_processes": [p for p in sibling_pids[cpu] if p["pinned_to_sibling"]],
            "cpu_stat_fields": fields[:10],
        })
    return siblings, result


def cpu_affinity():
    try:
        return sorted(os.sched_getaffinity(0))
    except AttributeError:
        import subprocess
        return parse_cpu_list(subprocess.check_output(
            ["taskset", "-pc", str(os.getpid())], text=True).split(":")[-1])


def probe(args):
    siblings, sibling_status = smt_status(args.target_cpu)
    loadparts = read_text("/proc/loadavg").split()
    try:
        affinity = cpu_affinity()
    except Exception as exc:
        affinity = [f"error: {exc}"]
    model = ""
    for line in read_text("/proc/cpuinfo").splitlines():
        if line.startswith("model name"):
            model = line.split(":", 1)[1].strip()
            break
    data = {
        "tag": args.tag,
        "phase": args.phase,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "epoch": round(time.time(), 3),
        "pid": os.getpid(),
        "python": os.sys.executable,
        "cpu_affinity": affinity,
        "target_cpu": args.target_cpu,
        "cpu_model": model,
        "governor": read_text(
            f"/sys/devices/system/cpu/cpu{args.target_cpu}/cpufreq/scaling_governor").strip(),
        "loadavg_1m": float(loadparts[0]) if len(loadparts) > 0 else None,
        "loadavg_5m": float(loadparts[1]) if len(loadparts) > 1 else None,
        "loadavg_15m": float(loadparts[2]) if len(loadparts) > 2 else None,
        "loadavg_raw": read_text("/proc/loadavg").strip(),
        "smt_siblings_list": siblings,
        "smt_sibling_status": sibling_status,
        "kernel": platform.release(),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "tag": args.tag, "phase": args.phase,
        "affinity": data["cpu_affinity"], "governor": data["governor"],
        "loadavg": data["loadavg_raw"], "smt_siblings": siblings,
        "smt_nonidle": {str(s["cpu"]): s["last_executed_nonidle_count"]
                        for s in sibling_status},
    }, sort_keys=True))


def event(args):
    rec = {
        "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
        "campaign_id": args.campaign,
        "type": args.type,
        "message": args.message,
    }
    path = Path(args.events)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_probe = sub.add_parser("probe")
    p_probe.add_argument("--tag", required=True)
    p_probe.add_argument("--phase", choices=["pre", "post"], required=True)
    p_probe.add_argument("--out", required=True)
    p_probe.add_argument("--target-cpu", type=int, default=8)
    p_probe.set_defaults(func=probe)
    p_event = sub.add_parser("event")
    p_event.add_argument("--events", required=True)
    p_event.add_argument("--campaign", required=True)
    p_event.add_argument("--type", required=True)
    p_event.add_argument("--message", required=True)
    p_event.set_defaults(func=event)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

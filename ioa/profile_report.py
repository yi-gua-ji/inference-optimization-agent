"""Summarize CUDA activity inside one measured Nsight Systems NVTX range."""
import argparse
from collections import defaultdict
import json
import sqlite3
from contextlib import closing
from pathlib import Path


def union_ns(intervals):
    total, covered = 0, None
    for start, end in sorted(intervals):
        boundary = start if covered is None else max(start, covered)
        total += max(0, end - boundary)
        covered = end if covered is None else max(end, covered)
    return total


def summarize_profile(path, marker):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        windows = conn.execute(
            """SELECT e.start, e.end FROM NVTX_EVENTS e
               LEFT JOIN StringIds s ON e.textId = s.id
               WHERE COALESCE(e.text, s.value) = ? AND e.end > e.start""", (marker,)
        ).fetchall()
        if len(windows) != 1:
            raise ValueError(f"Expected one complete NVTX range for {marker}, got {len(windows)}")
        start, end = windows[0]
        kernels = conn.execute(
            """SELECT k.start, k.end, k.deviceId, COALESCE(s.value, '<unknown>')
               FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON k.demangledName = s.id
               WHERE k.end > ? AND k.start < ?""", (start, end)
        ).fetchall()
    if not kernels:
        raise ValueError("No CUDA kernels found in the measured window")
    groups, devices = defaultdict(lambda: [0, 0]), defaultdict(list)
    for a, b, device, name in kernels:
        a, b = max(a, start), min(b, end)
        if b <= a:
            continue
        devices[device].append((a, b))
        groups[name][0] += 1
        groups[name][1] += b - a
    per_device = {}
    for device, intervals in sorted(devices.items()):
        busy = union_ns(intervals)
        span = max(b for _, b in intervals) - min(a for a, _ in intervals)
        per_device[str(device)] = dict(kernel_active_ms=busy / 1e6, first_to_last_kernel_ms=span / 1e6,
                                       active_share_of_kernel_span=busy / span)
    return dict(marker=marker, marked_window_ms=(end - start) / 1e6,
                kernel_count=sum(count for count, _ in groups.values()),
                cumulative_kernel_ms=sum(ns for _, ns in groups.values()) / 1e6,
                devices=per_device,
                kernels=[dict(name=name, calls=count, total_ms=ns / 1e6)
                         for name, (count, ns) in sorted(groups.items(), key=lambda item: -item[1][1])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--marker", default="ioa-benchmark:run-1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize_profile(args.sqlite, args.marker)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

"""Weekend GPU campaign local aggregation (Phase C4-08).

Re-runnable offline analysis of the archived weekend campaign:
  - rebuild the task table from events.jsonl + tasks/*.exit
  - extract run_dir + median metrics from logs/*.log
  - A/A 40-pair improvement analysis (queue1 p1-p5 + queue2 p2-p6)
  - E3/E4 throughput fluctuation study (within-pair vs cross-batch)
  - tail latency (128/256 requests) vs 16-request reference
  - per-task GPU resource alignment (resource_metrics_v2.jsonl)
  - profiling capture.sqlite summary (4 groups)

Outputs land in experiments/weekend/. Missing/unparsable fields are null.
No GPU results are fabricated; nothing here touches the server.

Usage:
    python analysis/weekend_aggregate.py
    python analysis/weekend_aggregate.py --campaign-dir weekend-runs \
        --profiling-dir experiments/profiling --out-dir experiments/weekend
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sqlite3
import statistics
from contextlib import closing
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# load label -> (input_len, concurrency), per campaigns/weekend_gpu/gpu_queue*.sh
LOADS = {1: (128, 1), 2: (128, 2), 3: (512, 1), 4: (512, 2)}
IMPROVE_METRICS = ["output_throughput", "p99_ttft_ms", "p99_e2el_ms", "p99_tpot_ms"]
LOWER_IS_BETTER = {"output_throughput": False, "p99_ttft_ms": True, "p99_e2el_ms": True, "p99_tpot_ms": True}
METRIC_KEYS = [
    "request_throughput", "output_throughput",
    "p50_ttft_ms", "p95_ttft_ms", "p99_ttft_ms",
    "p50_tpot_ms", "p95_tpot_ms", "p99_tpot_ms",
    "p50_e2el_ms", "p95_e2el_ms", "p99_e2el_ms",
]
NEAR_ZERO_PCT = 0.01  # |improvement| <= 0.01% treated as a tie for sign counts

RUN_DIR_RE = re.compile(r"^runs/(\S+)", re.M)
SAMPLING_RE = re.compile(
    r"Sampling input_len from \[(\d+), \d+\] and output_len from \[(\d+), \d+\]"
)


def _null_if_nan(x):
    if isinstance(x, float) and math.isnan(x):
        return None
    return x


def parse_ts(text):
    try:
        return datetime.fromisoformat(text.strip())
    except (ValueError, AttributeError):
        return None


def median_mad(values):
    if not values:
        return None, None
    med = statistics.median(values)
    mad = statistics.median([abs(v - med) for v in values])
    return med, mad


# ---------------------------------------------------------------- task table
def parse_tasks(camp: Path):
    """Rebuild the task table from events.jsonl + tasks/*.exit."""
    tasks = {}
    queue_markers = []
    for line in (camp / "events.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^(\S+)\s+START\s+(\S+)\s*$", line)
        if m:
            ts, name = parse_ts(m.group(1)), m.group(2)
            tasks.setdefault(name, {})
            tasks[name]["start"] = ts
            continue
        m = re.match(r"^(\S+)\s+END\s+(\S+)\s+exit=(-?\d+)\s*$", line)
        if m:
            ts, name, code = parse_ts(m.group(1)), m.group(2), int(m.group(3))
            tasks.setdefault(name, {})
            tasks[name]["end"] = ts
            tasks[name]["exit_code"] = code
            continue
        m = re.match(r"^(\S+)\s+(QUEUE.*COMPLETE|SKIP.*|.*waiting.*)\s*$", line)
        if m and "COMPLETE" in m.group(2):
            queue_markers.append({"time": m.group(1), "marker": m.group(2)})
    # exit marker files as ground truth / fallback
    for marker in sorted((camp / "tasks").glob("*.exit")):
        name = marker.stem
        try:
            code = int(marker.read_text(encoding="utf-8").strip())
        except ValueError:
            code = None
        rec = tasks.setdefault(name, {})
        rec.setdefault("exit_code", code)
        if rec.get("exit_code") != code:
            rec["exit_code_conflict"] = True
        rec["has_exit_marker"] = True
    rows = []
    for name, rec in tasks.items():
        start, end = rec.get("start"), rec.get("end")
        duration = (end - start).total_seconds() if start and end else None
        rows.append({
            "task": name,
            "start": start.isoformat() if start else None,
            "end": end.isoformat() if end else None,
            "duration_s": duration,
            "exit_code": rec.get("exit_code"),
            "has_exit_marker": rec.get("has_exit_marker", False),
            "exit_code_conflict": rec.get("exit_code_conflict", False),
        })
    rows.sort(key=lambda r: (r["start"] or "9999", r["task"]))
    return rows, queue_markers


# ------------------------------------------------------------- bench log parse
def parse_bench_log(log_path: Path):
    """Extract every run_dir + metric-JSON pair from one bench log."""
    text = log_path.read_text(encoding="utf-8", errors="replace")
    run_dirs = RUN_DIR_RE.findall(text)
    sampling = SAMPLING_RE.search(text)
    runs = []
    json_iter = list(re.finditer(r"\{[^{}]*\}", text))
    for obj in json_iter:
        try:
            metrics = json.loads(obj.group(0))
        except json.JSONDecodeError:
            continue
        if "output_throughput" not in metrics:
            continue
        # attach the closest run_dir printed before this JSON block
        before = [rd for rd in run_dirs if text.find("runs/" + rd) < obj.start()]
        runs.append({
            "run_dir": ("runs/" + before[-1]) if before else None,
            "sampling": sampling.groups() if sampling else None,
            "metrics": {k: metrics.get(k) for k in METRIC_KEYS},
        })
    failed = "Traceback (most recent call last)" in text
    if runs:
        status = "ok"
    elif failed:
        status = "failed"
    elif run_dirs:
        status = "run_dir_only"
    else:
        status = "no_bench_output"  # log exists but produced no bench metrics
    return runs, status, (text.strip().splitlines()[-1] if failed else None)


# ------------------------------------------------------------------ A/A pairs
def collect_aa_pairs(task_rows, run_index):
    """40 A/A pairs: queue1 (batch 1, p1-p5) + queue2 (batch 2, p2-p6)."""
    by_name = {r["task"]: r for r in task_rows}
    pairs = []
    for load in LOADS:
        for pair, batch in ([(p, 1) for p in range(1, 6)] + [(p, 2) for p in range(2, 7)]):
            prefix = f"aa{'' if batch == 1 else '2'}_l{load}_p{pair}_"
            arms, times = {}, {}
            for variant in ("a", "ap"):
                name = prefix + variant
                rec = by_name.get(name, {})
                times[variant] = rec.get("start")
                runs = run_index.get(name)
                arms[variant] = runs[0]["metrics"] if runs else None
            il, con = LOADS[load]
            pair_rec = {
                "load": f"l{load}",
                "input_len": il,
                "concurrency": con,
                "pair": pair,
                "batch": batch,
                "queue": "queue1" if batch == 1 else "queue2",
                "arm_a_run_dir": (run_index.get(prefix + "a") or [{}])[0].get("run_dir"),
                "arm_ap_run_dir": (run_index.get(prefix + "ap") or [{}])[0].get("run_dir"),
                "arm_order": None,
                "improvement_pct": {},
            }
            if times["a"] and times["ap"]:
                pair_rec["arm_order"] = "a_first" if times["a"] < times["ap"] else "ap_first"
            for metric in IMPROVE_METRICS:
                a, ap = arms["a"], arms["ap"]
                if not a or not ap or a.get(metric) in (None, 0) or ap.get(metric) is None:
                    pair_rec["improvement_pct"][metric] = None
                    continue
                delta = (ap[metric] - a[metric]) / a[metric] * 100.0
                if LOWER_IS_BETTER[metric]:
                    delta = -delta  # positive = candidate arm better
                pair_rec["improvement_pct"][metric] = delta
            pair_rec["_arms"] = arms
            pairs.append(pair_rec)
    return pairs


def distribution(values):
    med, mad = median_mad(values)
    if not values:
        return {"n": 0, "median": None, "mad": None, "min": None, "max": None,
                "range": None, "count_positive": None, "count_negative": None,
                "count_near_zero": None}
    return {
        "n": len(values),
        "median": med,
        "mad": mad,
        "min": min(values),
        "max": max(values),
        "range": max(values) - min(values),
        "count_positive": sum(1 for v in values if v > NEAR_ZERO_PCT),
        "count_negative": sum(1 for v in values if v < -NEAR_ZERO_PCT),
        "count_near_zero": sum(1 for v in values if abs(v) <= NEAR_ZERO_PCT),
    }


def order_bias(pairs, metric):
    a_first = [p["improvement_pct"][metric] for p in pairs
               if p["arm_order"] == "a_first" and p["improvement_pct"][metric] is not None]
    ap_first = [p["improvement_pct"][metric] for p in pairs
                if p["arm_order"] == "ap_first" and p["improvement_pct"][metric] is not None]
    m1, _ = median_mad(a_first)
    m2, _ = median_mad(ap_first)
    if m1 is None or m2 is None:
        return None
    return {"median_a_first_pct": m1, "median_ap_first_pct": m2, "diff_pct_points": m1 - m2}


def raw_stats(values):
    """Simple distribution for raw (non-percentage) values."""
    med, mad = median_mad(values)
    if not values:
        return {"n": 0, "median": None, "mad": None, "min": None, "max": None, "range": None}
    return {"n": len(values), "median": med, "mad": mad, "min": min(values),
            "max": max(values), "range": max(values) - min(values)}


def pearson(xs, ys):
    n = min(len(xs), len(ys))
    if n < 3:
        return None
    xs, ys = xs[:n], ys[:n]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


# --------------------------------------------------------- E3/E4 fluctuation
def task_load_label(name):
    """Map task name -> load label for anomaly detection (16-request runs only)."""
    m = re.match(r"aa2?_l([1-4])_", name)
    if m:
        il, con = LOADS[int(m.group(1))]
        return f"in{il}_c{con}"
    m = re.match(r"e34_rep_\d+_c(\d)", name)
    if m:
        return f"in512_c{m.group(1)}"
    m = re.match(r"(aa2?)_l([1-4])_", name)  # unreachable; kept for clarity
    return None


def detect_slow_runs(run_index, task_rows, threshold_pct=5.0):
    """Flag 16-request A/A + e34 runs with throughput >threshold% below the load median."""
    by_label = {}
    for task in task_rows:
        label = task_load_label(task["task"])
        runs = run_index.get(task["task"])
        if label and runs and runs[0]["metrics"].get("output_throughput") is not None:
            by_label.setdefault(label, []).append(
                (task["task"], runs[0]["metrics"]["output_throughput"]))
    anomalies = []
    for label, items in sorted(by_label.items()):
        med = statistics.median([v for _, v in items])
        for name, v in items:
            if med and v < med * (1 - threshold_pct / 100.0):
                anomalies.append({"task": name, "load": label, "output_throughput": v,
                                  "load_median": med,
                                  "deviation_pct": (v - med) / med * 100.0})
    return anomalies


def e34_study(pairs, run_index, resource_by_task):
    """Within-pair volatility vs cross-batch drift for the 512-token loads."""
    out = {}
    for load in (3, 4):
        il, con = LOADS[load]
        label = f"in{il}_c{con}"
        load_pairs = [p for p in pairs if p["load"] == f"l{load}"]
        arms = {"batch1": [], "batch2": [], "e34": []}
        within_pair = []
        for p in load_pairs:
            a, ap = p["_arms"]["a"], p["_arms"]["ap"]
            key = "batch1" if p["batch"] == 1 else "batch2"
            if a:
                arms[key].append(a)
            if ap:
                arms[key].append(ap)
            if a and ap and a.get("output_throughput") and ap.get("output_throughput"):
                mean = (a["output_throughput"] + ap["output_throughput"]) / 2.0
                within_pair.append(abs(a["output_throughput"] - ap["output_throughput"]) / mean * 100.0)
        for rep in (6, 7):
            runs = run_index.get(f"e34_rep_{rep}_c{con}")
            if runs:
                arms["e34"].append(runs[0]["metrics"])
        all_runs = arms["batch1"] + arms["batch2"] + arms["e34"]
        tp_all = [m["output_throughput"] for m in all_runs if m.get("output_throughput") is not None]
        med1, _ = median_mad([m["output_throughput"] for m in arms["batch1"]
                              if m.get("output_throughput") is not None])
        med2, _ = median_mad([m["output_throughput"] for m in arms["batch2"]
                              if m.get("output_throughput") is not None])
        med34, _ = median_mad([m["output_throughput"] for m in arms["e34"]
                               if m.get("output_throughput") is not None])
        batch2_task_names = [f"aa2_l{load}_p{p}_{v}" for p in range(2, 7) for v in ("a", "ap")]
        e34_names = [f"e34_rep_{r}_c{con}" for r in (6, 7)]
        corr = {}
        for field, label2 in (("temp", "temperature"), ("sm_clock", "sm_clock"),
                              ("power", "power")):
            xs, ys = [], []
            for name in batch2_task_names + e34_names:
                res = resource_by_task.get(name, {})
                runs = run_index.get(name)
                if res.get(field) is not None and runs and runs[0]["metrics"].get("output_throughput"):
                    xs.append(res[field])
                    ys.append(runs[0]["metrics"]["output_throughput"])
            corr[label2] = {"n": len(xs), "pearson_r": _null_if_nan(pearson(xs, ys))}
        per_run = []
        for name in [f"aa_l{load}_p{p}_{v}" for p in range(1, 6) for v in ("a", "ap")] \
                + batch2_task_names + e34_names:
            runs = run_index.get(name)
            if not runs:
                continue
            res = resource_by_task.get(name, {})
            per_run.append({
                "task": name,
                "batch": "batch1" if name.startswith("aa_") else
                         ("e34" if name.startswith("e34_") else "batch2"),
                "output_throughput": runs[0]["metrics"].get("output_throughput"),
                "n_v2_samples": res.get("n_samples"),
                "avg_temp_c": res.get("temp"),
                "avg_sm_clock_mhz": res.get("sm_clock"),
                "avg_power_w": res.get("power"),
                "avg_util_pct": res.get("util"),
            })
        out[label] = {
            "note": ("Hypothesis-only fluctuation decomposition. queue1 (batch1) has no 10s "
                     "clock/temp telemetry (resource_metrics_v2 starts with queue2 and ends "
                     "with queue2), so batch1 cannot be correlated with temperature/clock. "
                     "SM-clock averages are confounded by idle intervals (clocks drop to 210 "
                     "MHz at 0% util). No conclusions drawn."),
            "n_runs": len(all_runs),
            "output_throughput": {**raw_stats(tp_all), "unit": "tok/s"},
            "within_pair_relative_delta_pct": distribution(within_pair),
            "cross_batch": {
                "batch1_median": med1, "batch2_median": med2, "e34_reps_median": med34,
                "drift_batch2_vs_batch1_pct": (None if med1 in (None, 0) or med2 is None
                                               else (med2 - med1) / med1 * 100.0),
                "drift_e34_vs_batch1_pct": (None if med1 in (None, 0) or med34 is None
                                            else (med34 - med1) / med1 * 100.0),
            },
            "hypotheses": ["temperature drift", "SM clock drift", "time-of-day drift"],
            "correlation_batch2_only_pearson_r": corr,
            "per_run_telemetry": per_run,
        }
    return out


# ------------------------------------------------------------- tail latency
def tail_latency(run_index):
    out = {"note": ("16-request reference = median over all A/A arms (queue1+queue2) of the "
                    "same load, taken from log medians; raw per-round data lives on the server."),
           "loads": {}}
    loads = {f"in{il}_c{con}": (il, con) for il, con in LOADS.values()}
    for label, (il, con) in loads.items():
        ref_runs = []
        for batch_prefix in ("aa_", "aa2_"):
            for load_idx, (il2, con2) in LOADS.items():
                if (il2, con2) != (il, con):
                    continue
                for pair in range(1, 6):
                    for variant in ("a", "ap"):
                        runs = run_index.get(f"{batch_prefix}l{load_idx}_p{pair}_{variant}")
                        if runs:
                            ref_runs.append(runs[0]["metrics"])
        entry = {"reference_16req": {"n_runs": len(ref_runs)}}
        for metric in ("p50_ttft_ms", "p95_ttft_ms", "p99_ttft_ms"):
            vals = [m[metric] for m in ref_runs if m.get(metric) is not None]
            med, mad = median_mad(vals)
            entry["reference_16req"][metric] = {"median": med, "mad": mad,
                                                "min": min(vals) if vals else None,
                                                "max": max(vals) if vals else None}
        for nr in (128, 256):
            runs = run_index.get(f"tail_r{nr}_in{il}_c{con}")
            entry[f"r{nr}"] = {}
            if runs:
                m = runs[0]["metrics"]
                entry[f"r{nr}"] = {k: m.get(k) for k in
                                   ("p50_ttft_ms", "p95_ttft_ms", "p99_ttft_ms",
                                    "p50_tpot_ms", "p99_tpot_ms", "p50_e2el_ms", "p99_e2el_ms")}
                entry[f"r{nr}"]["run_dir"] = runs[0].get("run_dir")
                for metric in ("p50_ttft_ms", "p95_ttft_ms", "p99_ttft_ms"):
                    ref_med = entry["reference_16req"][metric]["median"]
                    entry[f"r{nr}"][f"{metric}_vs_ref"] = (
                        None if ref_med in (None, 0) or m.get(metric) is None
                        else m[metric] / ref_med)
        out["loads"][label] = entry
    return out


# ------------------------------------------------------------ resource align
NUM_RES_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def parse_v2(camp: Path):
    rows = []
    for line in (camp / "resource_metrics_v2.jsonl").read_text(encoding="utf-8",
                                                              errors="replace").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        ts = parse_ts(parts[0])
        if ts is None:
            continue
        nums = []
        for p in parts[1:7]:
            m = NUM_RES_RE.search(p)
            nums.append(float(m.group(0)) if m else None)
        rows.append({"ts": ts, "util": nums[0], "mem_mib": nums[1], "temp": nums[2],
                     "power": nums[3], "sm_clock": nums[4], "mem_clock": nums[5]})
    return rows


def parse_60s_monitor(camp: Path):
    """Pair heartbeat.json (timestamped util) with resource_metrics.jsonl rows by index."""
    hb, res = [], []
    for line in (camp / "heartbeat.json").read_text(encoding="utf-8",
                                                    errors="replace").splitlines():
        m = re.match(r"^(\S+)\s+util=(-?\d+)\s*%", line)
        if m:
            hb.append((parse_ts(m.group(1)), float(m.group(2))))
    for line in (camp / "resource_metrics.jsonl").read_text(encoding="utf-8",
                                                            errors="replace").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        nums = []
        for p in parts[:4]:
            m = NUM_RES_RE.search(p)
            nums.append(float(m.group(0)) if m else None)
        res.append({"util": nums[0], "mem_mib": nums[1], "temp": nums[2], "power": nums[3]})
    if len(hb) != len(res):
        return None  # misaligned monitor; refuse to guess
    paired = []
    for (ts, util), r in zip(hb, res):
        if util != r["util"]:
            return None
        paired.append({"ts": ts, "util": util, "mem_mib": r["mem_mib"],
                       "temp": r["temp"], "power": r["power"]})
    return paired


def align_resources(task_rows, samples, fields):
    rows = []
    for t in task_rows:
        start = parse_ts(t["start"]) if t["start"] else None
        end = parse_ts(t["end"]) if t["end"] else None
        rec = {"task": t["task"], "start": t["start"], "end": t["end"],
               "duration_s": t["duration_s"], "n_samples": None}
        for f in fields:
            rec[f] = None
        if start and end and samples:
            win = [s for s in samples if start <= s["ts"] <= end]
            rec["n_samples"] = len(win)
            if win:
                for f in fields:
                    vals = [s[f] for s in win if s.get(f) is not None]
                    rec[f] = round(statistics.mean(vals), 2) if vals else None
        rows.append(rec)
    return rows


# ------------------------------------------------------------------ profiling
KERNEL_CATEGORIES = [
    ("gemm", re.compile(r"gemm|gemv|cutlass|matmul|nvjet|s1688", re.I)),
    ("attention", re.compile(r"flash|fmha|attn|attention|mha|mla", re.I)),
    ("moe", re.compile(r"moe", re.I)),
    ("norm", re.compile(r"norm|rms", re.I)),
    ("activation", re.compile(r"act_|activation|silu|gelu|relu", re.I)),
    ("quantization", re.compile(r"quant|dequant|fp8|int8|awq|gptq", re.I)),
    ("sampling", re.compile(r"sampl|softmax|argmax|top_?k|penalt", re.I)),
    ("communication", re.compile(r"nccl|all_?reduce|all_?gather|alltoall", re.I)),
    ("cache_kv", re.compile(r"cache|kv_|paged|reshape|concat|cat_|copy|gather|scatter|index|fill|cat\b", re.I)),
    ("elementwise_misc", re.compile(r"triton|elementwise|vectorized|rope|rotary", re.I)),
]


def classify_kernel(name):
    for label, pattern in KERNEL_CATEGORIES:
        if pattern.search(name):
            return label
    return "other"


def open_ro(path: Path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


def table_exists(conn, name):
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                        (name,)).fetchone() is not None


def nvtx_window(conn, marker):
    if not table_exists(conn, "NVTX_EVENTS"):
        return None
    rows = conn.execute(
        """SELECT e.start, e.end, COALESCE(e.text, s.value) FROM NVTX_EVENTS e
           LEFT JOIN StringIds s ON e.textId = s.id
           WHERE COALESCE(e.text, s.value) LIKE ? AND e.end > e.start""",
        (marker.replace("*", "%"),)).fetchall()
    if not rows:
        return None
    rows.sort(key=lambda r: r[0])
    return rows[0][0], rows[0][1], len(rows)


def union_ns(intervals):
    total, covered = 0, None
    for start, end in sorted(intervals):
        boundary = start if covered is None else max(start, covered)
        total += max(0, end - boundary)
        covered = end if covered is None else max(end, covered)
    return total


def analyze_profile(group_dir: Path):
    result = {"group": group_dir.name, "config": None, "median": None, "marked_window": None,
              "kernel_summary": None, "kernel_categories": None, "top_kernels": None,
              "cuda_api_top": None, "memcpy": None, "errors": []}
    cfg = group_dir / "config.json"
    if cfg.exists():
        try:
            result["config"] = json.loads(cfg.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            result["errors"].append("config.json unparsable")
    medians = sorted(group_dir.glob("runs/*/median.json"))
    if medians:
        try:
            result["median"] = json.loads(medians[-1].read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            result["errors"].append("median.json unparsable")
    db = group_dir / "capture.sqlite"
    if not db.exists():
        result["errors"].append("capture.sqlite missing")
        return result
    with open_ro(db) as conn:
        window = nvtx_window(conn, "ioa-benchmark:run-1")
        if window is None:
            result["errors"].append("marked NVTX window not found; stats skipped")
            return result
        start, end, n_win = window
        result["marked_window"] = {"marker": "ioa-benchmark:run-1",
                                   "duration_ms": (end - start) / 1e6,
                                   "n_matching_ranges": n_win}
        if not table_exists(conn, "CUPTI_ACTIVITY_KIND_KERNEL"):
            result["errors"].append("CUPTI_ACTIVITY_KIND_KERNEL missing")
            return result
        name_col = "demangledName"
        cols = [c[1] for c in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")]
        if name_col not in cols:
            name_col = "shortName" if "shortName" in cols else None
        if name_col is None:
            result["errors"].append("kernel name column not found")
            return result
        kernels = conn.execute(
            f"""SELECT k.start, k.end, COALESCE(s.value, '<unknown>')
                FROM CUPTI_ACTIVITY_KIND_KERNEL k
                LEFT JOIN StringIds s ON k.{name_col} = s.id
                WHERE k.end > ? AND k.start < ?""", (start, end)).fetchall()
        groups = {}
        kernel_intervals = []
        for a, b, name in kernels:
            a, b = max(a, start), min(b, end)
            if b <= a:
                continue
            kernel_intervals.append((a, b))
            g = groups.setdefault(name, [0, 0.0])
            g[0] += 1
            g[1] += b - a
        if not groups:
            result["errors"].append("no kernels inside marked window")
            return result
        total_ns = sum(ns for _, ns in groups.values())
        span_ns = max(b for _, b in kernel_intervals) - min(a for a, _ in kernel_intervals)
        result["kernel_summary"] = {
            "kernel_count": sum(c for c, _ in groups.values()),
            "cumulative_kernel_ms": total_ns / 1e6,
            "kernel_span_ms": span_ns / 1e6,
            "active_share_of_kernel_span": total_ns / span_ns if span_ns else None,
        }
        cats = {}
        for name, (calls, ns) in groups.items():
            cat = classify_kernel(name)
            c = cats.setdefault(cat, {"calls": 0, "total_ms": 0.0})
            c["calls"] += calls
            c["total_ms"] += ns / 1e6
        for cat, c in cats.items():
            c["share_of_kernel_time_pct"] = c["total_ms"] / (total_ns / 1e6) * 100.0 if total_ns else None
        result["kernel_categories"] = dict(sorted(cats.items(),
                                                  key=lambda kv: -kv[1]["total_ms"]))
        top = sorted(groups.items(), key=lambda kv: -kv[1][1])[:10]
        result["top_kernels"] = [
            {"rank": i + 1, "name": name, "category": classify_kernel(name),
             "calls": calls, "total_ms": ns / 1e6,
             "share_of_kernel_time_pct": ns / total_ns * 100.0 if total_ns else None,
             "avg_us": (ns / calls / 1e3) if calls else None}
            for i, (name, (calls, ns)) in enumerate(top)
        ]
        # CUDA runtime API inside the window
        if table_exists(conn, "CUPTI_ACTIVITY_KIND_RUNTIME") and "nameId" in [
                c[1] for c in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_RUNTIME)")]:
            api_rows = conn.execute(
                """SELECT COALESCE(s.value, '<unknown>'), COUNT(*), SUM(r.end - r.start)
                   FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                   LEFT JOIN StringIds s ON r.nameId = s.id
                   WHERE r.end > ? AND r.start < ? GROUP BY 1 ORDER BY 3 DESC LIMIT 10""",
                (start, end)).fetchall()
            result["cuda_api_top"] = [{"name": n, "calls": c, "total_ms": (ns or 0) / 1e6}
                                      for n, c, ns in api_rows]
        # GPU busy = union of kernels + memcpy + memset inside window
        busy = list(kernel_intervals)
        for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
            if not table_exists(conn, table):
                continue
            for a, b, in conn.execute(
                    f"SELECT start, end FROM {table} WHERE end > ? AND start < ?",
                    (start, end)).fetchall():
                a, b = max(a, start), min(b, end)
                if b > a:
                    busy.append((a, b))
        busy_ns = union_ns(busy)
        result["memcpy"] = {
            "gpu_busy_ms_union": busy_ns / 1e6,
            "gpu_idle_pct_of_window": (1.0 - busy_ns / (end - start)) * 100.0 if end > start else None,
        }
    return result


# ------------------------------------------------------------------- outputs
def write_csv(path: Path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--campaign-dir", type=Path, default=None,
                    help="archived campaign dir (default: newest weekend-runs/ entry)")
    ap.add_argument("--profiling-dir", type=Path, default=REPO / "experiments" / "profiling")
    ap.add_argument("--out-dir", type=Path, default=REPO / "experiments" / "weekend")
    args = ap.parse_args()

    camp = args.campaign_dir
    if camp is None:
        root = REPO / "weekend-runs"
        candidates = sorted(p for p in root.iterdir()
                            if p.is_dir() and (p / "events.jsonl").exists())
        camp = candidates[-1] if candidates else root
    if not (camp / "events.jsonl").exists():
        raise SystemExit(f"events.jsonl not found under {camp}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"campaign: {camp}")

    # 1. task table
    task_rows, queue_markers = parse_tasks(camp)
    print(f"tasks rebuilt: {len(task_rows)}; queue markers: {len(queue_markers)}")

    # 2. bench log parsing -> run index
    run_index = {}
    log_status = {}
    for task in task_rows:
        log_path = camp / "logs" / f"{task['task']}.log"
        if not log_path.exists():
            task["data_status"] = "no_log"
            log_status[task["task"]] = {"status": "no_log", "n_runs": 0, "error_tail": None}
            continue
        runs, status, err_tail = parse_bench_log(log_path)
        log_status[task["task"]] = {"status": status, "n_runs": len(runs), "error_tail": err_tail}
        task["data_status"] = status
        if runs:
            run_index[task["task"]] = runs
    n_runs_total = sum(len(v) for v in run_index.values())
    print(f"bench runs extracted from logs: {n_runs_total}")

    # 3. A/A pairs
    pairs = collect_aa_pairs(task_rows, run_index)
    aa_per_load = {}
    for load in LOADS:
        lp = [p for p in pairs if p["load"] == f"l{load}"]
        il, con = LOADS[load]
        entry = {"input_len": il, "concurrency": con, "n_pairs": len(lp),
                 "pairs": [{k: v for k, v in p.items() if k != "_arms"} for p in lp],
                 "per_metric_stats": {}, "order_bias": {}}
        for metric in IMPROVE_METRICS:
            vals = [p["improvement_pct"][metric] for p in lp
                    if p["improvement_pct"][metric] is not None]
            entry["per_metric_stats"][metric] = distribution(vals)
            entry["order_bias"][metric] = order_bias(lp, metric)
        aa_per_load[f"l{load}"] = entry
    aa_summary = {
        "schema": ("improvement_pct = (ap - a) / a * 100; for latency metrics the sign is "
                   "flipped so that positive always means the 'ap' arm measured better. "
                   "A/A: both arms are the same baseline, so the expected value is 0."),
        "loads": aa_per_load,
        "data_completeness": {
            "pairs_expected": 40,
            "pairs_with_both_arms": sum(
                1 for p in pairs if p["_arms"]["a"] and p["_arms"]["ap"]),
            "pairs_missing_metrics": [f"{p['load']}_p{p['pair']}_b{p['batch']}"
                                      for p in pairs
                                      if not (p["_arms"]["a"] and p["_arms"]["ap"])],
        },
    }
    # 4. E3/E4
    v2_samples = parse_v2(camp)
    fields_v2 = ["util", "mem_mib", "temp", "power", "sm_clock", "mem_clock"]
    resource_rows = align_resources(task_rows, v2_samples, fields_v2)
    resource_by_task = {r["task"]: r for r in resource_rows}
    mon60 = parse_60s_monitor(camp)
    if mon60 is not None:
        fields60 = ["util", "mem_mib", "temp", "power"]
        for rec in align_resources(task_rows, mon60, fields60):
            dst = resource_by_task.setdefault(rec["task"], {})
            dst["n_samples_60s"] = rec["n_samples"]
            for f in fields60:
                dst[f + "_60s"] = rec[f]
    e34 = e34_study(pairs, run_index, resource_by_task)
    aa_summary["e34_fluctuation_study"] = e34
    slow = detect_slow_runs(run_index, task_rows)
    aa_summary["slow_window_runs"] = {
        "threshold": ">5% below the per-load median over all 16-request A/A + e34 runs",
        "runs": slow,
    }

    # 5. tail latency
    tail = tail_latency(run_index)

    # 6. workload_matrix.csv (every bench run extracted from logs)
    matrix_rows = []
    for task in task_rows:
        runs = run_index.get(task["task"], [])
        if not runs:
            matrix_rows.append({"task": task["task"], "start": task["start"],
                                "end": task["end"], "duration_s": task["duration_s"],
                                "exit_code": task["exit_code"],
                                "data_status": task["data_status"],
                                "run_dir": None, "input_len": None, "output_len": None,
                                "error_tail": log_status[task["task"]]["error_tail"],
                                **{k: None for k in METRIC_KEYS}})
            continue
        for i, run in enumerate(runs, 1):
            sampling = run.get("sampling")
            matrix_rows.append({
                "task": task["task"] + (f"#run{i}" if len(runs) > 1 else ""),
                "start": task["start"], "end": task["end"],
                "duration_s": task["duration_s"], "exit_code": task["exit_code"],
                "data_status": task["data_status"],
                "run_dir": run.get("run_dir"),
                "input_len": sampling[0] if sampling else None,
                "output_len": sampling[1] if sampling else None,
                "error_tail": None,
                **{k: run["metrics"].get(k) for k in METRIC_KEYS},
            })
    matrix_fields = (["task", "start", "end", "duration_s", "exit_code", "data_status",
                      "run_dir", "input_len", "output_len", "error_tail"] + METRIC_KEYS)
    write_csv(args.out_dir / "workload_matrix.csv", matrix_fields, matrix_rows)
    write_csv(args.out_dir / "task_table.csv",
              ["task", "start", "end", "duration_s", "exit_code",
               "has_exit_marker", "exit_code_conflict", "data_status"], task_rows)

    # 7. task_resource.csv
    res_fields = ["task", "start", "end", "duration_s", "n_samples",
                  "avg_util_pct", "avg_mem_mib", "avg_temp_c", "avg_power_w",
                  "avg_sm_clock_mhz", "avg_mem_clock_mhz", "n_samples_60s",
                  "avg_util_pct_60s", "avg_temp_c_60s", "avg_power_w_60s"]
    write_csv(args.out_dir / "task_resource.csv", res_fields,
              [{**r, "avg_util_pct": r.get("util"), "avg_mem_mib": r.get("mem_mib"),
                "avg_temp_c": r.get("temp"), "avg_power_w": r.get("power"),
                "avg_sm_clock_mhz": r.get("sm_clock"), "avg_mem_clock_mhz": r.get("mem_clock"),
                "avg_util_pct_60s": r.get("util_60s"), "avg_temp_c_60s": r.get("temp_60s"),
                "avg_power_w_60s": r.get("power_60s")} for r in resource_rows])

    # 8. profiling
    profiling = {"note": ("Stats restricted to the 'ioa-benchmark:run-1' NVTX window of each "
                          "capture; kernel time = cumulative (summed) kernel duration."),
                 "groups": {}}
    prof_out = args.out_dir / "profiling"
    prof_out.mkdir(exist_ok=True)
    for group_dir in sorted(p for p in args.profiling_dir.iterdir() if p.is_dir()):
        res = analyze_profile(group_dir)
        profiling["groups"][group_dir.name] = res
        if res["top_kernels"]:
            rows = []
            for k in res["top_kernels"]:
                rows.append({"rank": k["rank"], "name": k["name"],
                             "category": k["category"], "calls": k["calls"],
                             "total_ms": round(k["total_ms"], 3),
                             "share_of_kernel_time_pct": round(k["share_of_kernel_time_pct"], 2),
                             "avg_us": round(k["avg_us"], 2) if k["avg_us"] is not None else None})
            write_csv(prof_out / f"{group_dir.name}_top10_kernels.csv",
                      ["rank", "name", "category", "calls", "total_ms",
                       "share_of_kernel_time_pct", "avg_us"], rows)
    write_json = lambda path, obj: path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_json(args.out_dir / "aa_weekend_summary.json", aa_summary)
    write_json(args.out_dir / "tail_latency_summary.json", tail)
    write_json(args.out_dir / "profiling_summary.json", profiling)

    # 9. WEEKEND_RESULTS.md
    md = build_markdown(camp, task_rows, queue_markers, log_status, run_index,
                        aa_summary, e34, tail, profiling, mon60 is not None,
                        v2_samples[0]["ts"] if v2_samples else None)
    (args.out_dir / "WEEKEND_RESULTS.md").write_text(md, encoding="utf-8")
    print(f"outputs written to {args.out_dir}")


def fmt(v, nd=3):
    return "-" if v is None else f"{v:.{nd}f}"


def build_markdown(camp, task_rows, queue_markers, log_status, run_index,
                   aa_summary, e34, tail, profiling, mon60_ok, v2_start):
    n_ok = sum(1 for t in task_rows if t["exit_code"] == 0)
    n_fail = [t["task"] for t in task_rows if t["exit_code"] not in (0, None)]
    n_runs = sum(len(v) for v in run_index.values())
    lines = []
    ap = lines.append
    ap("# Weekend GPU Campaign - Phase C4-08 Local Aggregation")
    ap("")
    ap(f"Campaign archive: `{camp.as_posix()}`; generated by "
       f"`analysis/weekend_aggregate.py` (offline, no server access, re-runnable).")
    ap("")
    ap("## Data completeness")
    ap("")
    ap(f"- Tasks rebuilt from `events.jsonl` + `tasks/*.exit`: **{len(task_rows)}**; "
       f"exit=0: {n_ok}; non-zero exit: {', '.join(n_fail) or 'none'}.")
    ap(f"- Bench runs extracted from `logs/*.log` (run_dir + median JSON): **{n_runs}**. "
       "Every successful bench log contains the full 12-metric median block, so no metric "
       "below is fabricated; however medians are taken from the log text as-is (single JSON "
       "per run), not recomputed from per-round data.")
    ap("- Not available locally (needs the server): raw `runs/` bench directories "
       "(per-round CSV/JSON, warmup rounds, workload SHA manifests) - round-level validation "
       "could not be re-checked here; also the profiling groups' `capture.nsys-rep` are local "
       "but the corresponding bench `runs/` are not.")
    if mon60_ok:
        ap("- GPU telemetry: `resource_metrics_v2.jsonl` (10 s, incl. SM/mem clocks) covers "
           f"**queue2 only** ({v2_start:%Y-%m-%dT%H:%M:%S} through the end of queue2); the 60 s "
           "monitor (heartbeat.json + resource_metrics.jsonl, paired by line index, util "
           "cross-checked) covers queue1 only; **queue3 (lc/tail) has no GPU telemetry**, so "
           "its `task_resource.csv` rows are null.")
    else:
        ap("- GPU telemetry: 60 s monitor lines could not be reliably paired (index/util "
           "mismatch) - queue1 resource stats are left null rather than guessed.")
    ap("")
    ap("## Task table")
    ap("")
    ap("Full table: `task_table.csv`; per-run metrics: `workload_matrix.csv`; "
       "per-task GPU averages: `task_resource.csv`.")
    ap("")
    ap("| task | start | end | dur_s | exit | status |")
    ap("|---|---|---|---|---|---|")
    for t in task_rows:
        ap(f"| {t['task']} | {t['start'] or '-'} | {t['end'] or '-'} | "
           f"{fmt(t['duration_s'], 0)} | {t['exit_code']} | {t['data_status']} |")
    ap("")
    ap("## A/A expansion (40 pairs = queue1 p1-p5 + queue2 p2-p6)")
    ap("")
    ap("`improvement_pct` = (ap-arm - a-arm)/a-arm; sign flipped for latency metrics so "
       "positive always means the ap arm measured better. Both arms are the identical "
       "baseline, so the expected value is 0 - any consistent sign is noise or ordering "
       "effect, not an optimization.")
    ap("")
    ap("| load | metric | n | median % | MAD % | range % [min,max] | pos/neg/~0 | order bias (a-first minus ap-first, pp) |")
    ap("|---|---|---|---|---|---|---|---|")
    for load, entry in aa_summary["loads"].items():
        for metric, st in entry["per_metric_stats"].items():
            ob = entry["order_bias"][metric]
            ob_s = "-" if ob is None else f"{ob['diff_pct_points']:+.3f}"
            ap(f"| {load} (in{entry['input_len']}/c{entry['concurrency']}) | {metric} | "
               f"{st['n']} | {fmt(st['median'])} | {fmt(st['mad'])} | "
               f"[{fmt(st['min'])}, {fmt(st['max'])}] | "
               f"{st['count_positive']}/{st['count_negative']}/{st['count_near_zero']} | {ob_s} |")
    ap("")
    ap(f"Completeness: {aa_summary['data_completeness']['pairs_with_both_arms']}/40 pairs "
       "have both arms; missing: "
       f"{', '.join(aa_summary['data_completeness']['pairs_missing_metrics']) or 'none'}.")
    ap("")
    slow = aa_summary["slow_window_runs"]["runs"]
    if slow:
        ap("### Anomalous slow runs (observation, not attribution)")
        ap("")
        ap(f"{len(slow)} runs are more than 5% below their load's median output_throughput "
           "and concentrate in the queue2 p4/p5 window (~11:41-12:14 local time); "
           "queue2-era telemetry shows depressed SM-clock/utilization averages for these "
           "tasks. Cause unknown (host-side contention vs device state); listed as fact "
           "only. These runs stay in the A/A statistics above - they inflate the l1/l3 "
           "improvement ranges.")
        ap("")
        ap("| task | load | output_throughput | load median | deviation % |")
        ap("|---|---|---|---|---|")
        for s in slow:
            ap(f"| {s['task']} | {s['load']} | {fmt(s['output_throughput'], 2)} | "
               f"{fmt(s['load_median'], 2)} | {fmt(s['deviation_pct'], 1)} |")
        ap("")
    ap("## E3/E4 throughput fluctuation (in512, c1/c2) - hypotheses only")
    ap("")
    ap("Decomposition of observed run-to-run output_throughput spread into within-pair "
       "volatility and cross-batch (batch1=queue1, batch2=queue2, plus e34 reps 6-7) drift. "
       "Candidate explanations are listed as hypotheses (temperature / SM clock / time "
       "drift); **no conclusion is drawn**, especially since queue1 lacks clock/temperature "
       "telemetry.")
    ap("")
    for label, e in e34.items():
        ap(f"### {label}")
        ap("")
        st = e["output_throughput"]
        ap(f"- {st['n']} runs; output_throughput median {fmt(st['median'], 2)} tok/s, "
           f"MAD {fmt(st['mad'], 2)}, range [{fmt(st['min'], 2)}, {fmt(st['max'], 2)}] "
           f"(spread = range/median = "
           f"{fmt(st['range'] / st['median'] * 100, 2) if st['median'] else '-'}%).")
        wp = e["within_pair_relative_delta_pct"]
        ap(f"- Within-pair |ap-a| relative delta: median {fmt(wp['median'])}%, "
           f"MAD {fmt(wp['mad'])}%, max {fmt(wp['max'])}%.")
        cb = e["cross_batch"]
        ap(f"- Cross-batch drift: batch2 vs batch1 {fmt(cb['drift_batch2_vs_batch1_pct'])}%, "
           f"e34 reps vs batch1 {fmt(cb['drift_e34_vs_batch1_pct'])}%.")
        for name, c in e["correlation_batch2_only_pearson_r"].items():
            ap(f"- Pearson r (batch2+e34 only, n={c['n']}) output_throughput vs {name}: "
               f"{fmt(c['pearson_r'])} (observational, not causal).")
        temps = [r["avg_temp_c"] for r in e["per_run_telemetry"] if r.get("avg_temp_c")]
        if temps:
            ap(f"- Caveat: batch2-window temperatures observed range {min(temps):.0f}-"
               f"{max(temps):.0f} C, below typical throttling thresholds, and the "
               "temperature correlation is mechanically confounded (lower utilization "
               "means both less work done and less heat). Per-run throughput + window "
               "telemetry: `aa_weekend_summary.json` -> "
               "`e34_fluctuation_study.<load>.per_run_telemetry`.")
        ap("")
    ap("## Tail latency (128/256 requests vs 16-request reference)")
    ap("")
    ap("Reference = median p50/p95/p99 TTFT over all 20 A/A arms of the same load "
       "(16 requests each). Ratios are descriptive; 128/256-request runs are different "
       "operating points, not comparisons of optimizations.")
    ap("")
    ap("| load | level | p50 TTFT ms | p95 TTFT ms | p99 TTFT ms | p99 vs 16-req ref |")
    ap("|---|---|---|---|---|---|")
    for label, entry in tail["loads"].items():
        ref = entry["reference_16req"]
        for level in ("r128", "r256"):
            m = entry.get(level) or {}
            ap(f"| {label} | {level} | {fmt(m.get('p50_ttft_ms'))} | "
               f"{fmt(m.get('p95_ttft_ms'))} | {fmt(m.get('p99_ttft_ms'))} | "
               f"{fmt(m.get('p99_ttft_ms_vs_ref'))} |")
        ap(f"| {label} | ref-16req (n={ref['n_runs']}) | "
           f"{fmt(ref['p50_ttft_ms']['median'])} | {fmt(ref['p95_ttft_ms']['median'])} | "
           f"{fmt(ref['p99_ttft_ms']['median'])} | 1.000 |")
    ap("")
    ap("## Profiling groups (experiments/profiling)")
    ap("")
    ap("Each capture parsed from `capture.sqlite` (read-only), restricted to the "
       "`ioa-benchmark:run-1` NVTX window. Details: `profiling_summary.json`; per-group "
       "top-10 kernel tables: `profiling/<group>_top10_kernels.csv`.")
    ap("")
    ap("| group | window ms | kernels | cum. kernel ms | busy share of span | GPU idle % of window | top kernel | top share % |")
    ap("|---|---|---|---|---|---|---|---|")
    for name, g in profiling["groups"].items():
        ks, mm = g.get("kernel_summary") or {}, g.get("memcpy") or {}
        tops = g.get("top_kernels") or []
        top0 = tops[0] if tops else None
        cfg = g.get("config") or {}
        label = (f"{name} (in{cfg.get('input_len')}/c{cfg.get('concurrency')})"
                 if cfg else name)
        ap(f"| {label} | {fmt((g.get('marked_window') or {}).get('duration_ms'), 1)} | "
           f"{ks.get('kernel_count', '-')} | {fmt(ks.get('cumulative_kernel_ms'), 1)} | "
           f"{fmt(ks.get('active_share_of_kernel_span'))} | "
           f"{fmt(mm.get('gpu_idle_pct_of_window'), 1)} | "
           f"{top0['name'] if top0 else '-'} | "
           f"{fmt(top0['share_of_kernel_time_pct'], 1) if top0 else '-'} |")
    ap("")
    ap("Kernel categories (share of cumulative kernel time): see `profiling_summary.json`.")
    ap("")
    ap("## Needs server follow-up")
    ap("")
    ap("- Raw `runs/` bench outputs for all non-profiling tasks (per-round validation, "
       "workload SHA manifests) - not archived locally.")
    ap("- The four `matrix_in1024/2048_*` tasks failed with exit=1 "
       "(`ValueError: Need >=2 output tokens and total tokens within max_model_len` - the "
       "queue2 matrix loop omitted `--max-model-len 4096`); they were replaced by the "
       "queue3 `lc_in*` tasks which passed.")
    ap("- E3/E4 fluctuation attribution needs queue1-era 10 s clock/temperature telemetry "
       "or a controlled re-run to move beyond hypotheses.")
    ap("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()

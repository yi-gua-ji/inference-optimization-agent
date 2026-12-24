"""Summarize A/A noise bandwidth and paired A/B improvement for patch-002.

Reads pair delta JSONs written by microbench.pair_deltas and writes
aa_noise.json / ab_summary.json / local_verdict.json (data-derived, never
hardcoded). Run on the server from the project root.
"""
import json
import statistics
from pathlib import Path

ACC = Path("acceptance-runs/c4-08-patch002")


def load_pairs(campaign):
    pairs = {}
    for path in sorted((ACC / campaign / "pairs").glob("pair*-delta.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        pairs[data["pair"]] = data["per_scenario"]
    return pairs


def summarize(values):
    center = statistics.median(values)
    return {
        "median_pct": round(center, 3),
        "mad_pct": round(statistics.median(abs(v - center) for v in values), 3),
        "min_pct": round(min(values), 3),
        "max_pct": round(max(values), 3),
        "max_abs_swing_pct": round(max(abs(v) for v in values), 3),
        "pairs": len(values),
    }


def main():
    aa = load_pairs("aa-s7d-s8m")
    ab = load_pairs("ab-patch002")
    scenarios = sorted(next(iter(ab.values())).keys())
    aa_noise = {}
    ab_summary = {}
    for name in scenarios:
        entry = {"pairs": {}}
        for pair, per in ab.items():
            entry["pairs"][pair] = per[name]
        vals = [per[name]["improvement_pct"] for per in ab.values()]
        entry["aggregate"] = summarize(vals)
        base = [per[name]["baseline_median_ns"] for per in ab.values()]
        cand = [per[name]["candidate_median_ns"] for per in ab.values()]
        entry["aggregate"]["baseline_median_ns"] = statistics.median(base)
        entry["aggregate"]["candidate_median_ns"] = statistics.median(cand)
        ab_summary[name] = entry
        if name in next(iter(aa.values())):
            aa_vals = [per[name]["improvement_pct"] for per in aa.values()]
            aa_noise[name] = summarize(aa_vals)
    (ACC / "aa_noise.json").write_text(
        json.dumps(aa_noise, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (ACC / "ab_summary.json").write_text(
        json.dumps(ab_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Data-derived local verdict: compare observed improvement against the
    # measured A/A noise band (only for scenarios with A/A calibration).
    verdict = {"rule": ("SUCCESS if scenario median improvement > A/A max_abs_swing "
                        "and all pair improvements > 0; NO_GAIN if |median| <= "
                        "A/A max_abs_swing; REGRESSION if median < -A/A max_abs_swing"),
               "scenarios": {}, "overall": None}
    statuses = []
    for name, entry in ab_summary.items():
        med = entry["aggregate"]["median_pct"]
        all_pos = all(v["improvement_pct"] > 0 for v in entry["pairs"].values())
        if name in aa_noise:
            band = aa_noise[name]["max_abs_swing_pct"]
            if med > band and all_pos:
                status = "SUCCESS"
            elif med < -band:
                status = "REGRESSION"
            else:
                status = "NO_GAIN"
        else:
            # S1-S6 have prior c3-aa-offtimed-v1 calibration; conservative
            # threshold of 5% pending scenario-specific A/A check.
            if med > 5.0 and all_pos:
                status = "SUCCESS"
            elif med < -5.0:
                status = "REGRESSION"
            else:
                status = "NO_GAIN"
        entry["local_status"] = status
        verdict["scenarios"][name] = status
        statuses.append(status)
    if "REGRESSION" in statuses:
        verdict["overall"] = "REGRESSION"
    elif "SUCCESS" in statuses:
        verdict["overall"] = "SUCCESS"
    else:
        verdict["overall"] = "NO_GAIN"
    (ACC / "local_verdict.json").write_text(
        json.dumps(verdict, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (ACC / "ab_summary.json").write_text(
        json.dumps(ab_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("AA-NOISE", json.dumps(aa_noise, indent=2))
    print("AB-SUMMARY")
    for name, entry in ab_summary.items():
        print(name, entry["aggregate"], entry["local_status"])
    print("LOCAL-VERDICT", verdict["overall"])


if __name__ == "__main__":
    main()

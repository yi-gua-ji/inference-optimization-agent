"""F-04.5 data-derived analyzer for the v2 3-pair AB/BA L3 campaign.

Writes ONLY ab_summary_v2.json and aa_noise_v2.json under
acceptance-runs/c4-08-patch002/. Never overwrites the original
ab_summary.json / aa_noise.json / local_verdict.json.

A/A noise for S7-D/S8-M is populated ONLY from genuine A/A-only pair deltas
in aa-s7d-s8m-v2/pairs/. If those measurements do not exist yet, the S7-D /
S8-M entries are left absent (empty object) - never fabricated from A/B data.
"""
import json
import statistics
from pathlib import Path

ACC = Path("acceptance-runs/c4-08-patch002")
CAMPAIGN = ACC / "ab-patch002-v2"


def load_pairs(directory):
    pairs = {}
    for path in sorted(directory.glob("pair*-delta.json")):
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
    ab = load_pairs(CAMPAIGN / "pairs")
    if not ab:
        raise SystemExit("no pair deltas found in %s" % (CAMPAIGN / "pairs"))
    scenarios = sorted(next(iter(ab.values())).keys())
    ab_summary = {}
    for name in scenarios:
        entry = {"pairs": {pair: per[name]
                           for pair, per in sorted(ab.items())}}
        vals = [per[name]["improvement_pct"] for per in ab.values()]
        agg = summarize(vals)
        agg["baseline_median_ns"] = statistics.median(
            [per[name]["baseline_median_ns"] for per in ab.values()])
        agg["candidate_median_ns"] = statistics.median(
            [per[name]["candidate_median_ns"] for per in ab.values()])
        entry["aggregate"] = agg
        entry["local_status"] = "PENDING_AA"
        ab_summary[name] = entry

    aa_noise = {}
    aa = load_pairs(ACC / "aa-s7d-s8m-v2" / "pairs")
    if aa:
        for name in ("S7-D", "S8-M"):
            if all(name in per for per in aa.values()):
                aa_noise[name] = summarize(
                    [per[name]["improvement_pct"] for per in aa.values()])

    (ACC / "ab_summary_v2.json").write_text(
        json.dumps(ab_summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    (ACC / "aa_noise_v2.json").write_text(
        json.dumps(aa_noise, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print("AB-SUMMARY-V2")
    for name, entry in ab_summary.items():
        print(name, entry["aggregate"], entry["local_status"])
    print("AA-NOISE-V2", json.dumps(aa_noise, indent=2))


if __name__ == "__main__":
    main()

"""Build L3-level verdicts for the C4-05-C degraded candidates from the
archived pair deltas, compared against calibrated thresholds."""
import json
import statistics
from pathlib import Path

THRESHOLDS = {"S1": 5.0, "S2": 3.0, "S3": 3.5, "S4": 3.5, "S5": 3.0,
              "S6": 2.0}
root = Path("experiments/microbenchmark/c4-05c")
report = {}
for us in ("7", "37", "111"):
    deltas = {}
    for path in sorted((root / us / "pairs").glob("pair*-delta.json")):
        pair = json.loads(path.read_text(encoding="utf-8"))
        for scenario, record in pair["per_scenario"].items():
            deltas.setdefault(scenario, []).append(
                record["improvement_pct"])
    scenarios = {}
    regressions = []
    for scenario, values in sorted(deltas.items()):
        median = round(statistics.median(values), 3)
        beyond = median <= -THRESHOLDS[scenario]
        scenarios[scenario] = {"median_improvement_pct": median,
                               "pairs": len(values),
                               "threshold_pct": THRESHOLDS[scenario],
                               "regression_beyond_tolerance": beyond}
        if beyond:
            regressions.append(scenario)
    verdict = "PERFORMANCE_REGRESSION" if regressions else "INCONCLUSIVE"
    report[f"spin_{us}us"] = {"scenarios": scenarios,
                              "regressed_scenarios": regressions,
                              "l3_verdict": verdict}
out = root / "verdicts-l3.json"
out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
for name, data in report.items():
    print(f"{name}: {data['l3_verdict']} "
          f"({len(data['regressed_scenarios'])}/6 scenarios beyond tolerance)")

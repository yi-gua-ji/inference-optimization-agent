"""Build the C4-08 C1 formal verdict from real L1-L4 evidence on chunge."""
import json
import statistics
from pathlib import Path

ROOT = Path("/home/ycg/experiments/inference-optimization-agent")
ACC = ROOT / "acceptance-runs" / "c4-08-patch001-l4"
C1 = ROOT / "acceptance-runs" / "c4-08-patch001"
L4 = ACC / "l4"

agg = json.loads((L4 / "aggregate.json").read_text(encoding="utf-8"))
arms = {}
for p in sorted((L4 / "arms").glob("*/arm_identity.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    arms[d["arm_id"]] = d

# Per-pair improvement from arm medians (matches L4 driver's pair_deltas)
pair_deltas = json.loads((L4 / "pair_deltas.json").read_text(encoding="utf-8"))
hard = ("output_throughput", "p50_ttft_ms", "p95_ttft_ms", "p99_ttft_ms",
        "p50_tpot_ms", "p95_tpot_ms", "p99_tpot_ms", "p50_e2el_ms",
        "p95_e2el_ms", "p99_e2el_ms")
per_load = {}
for load in ("E1", "E2", "E3", "E4"):
    keys = [k for k in pair_deltas if k.startswith(agg["per_load"][load]["load_label"] + "-pair")
            and "per_metric_improvement_pct" in pair_deltas[k]]
    m = agg["per_load"][load]["improvement_pct"]
    per_load[load] = {
        "pairs": len(keys),
        "output_throughput_pct": m["output_throughput"],
        "best_hard_delta_pct": max(abs(m[k]) for k in hard),
        "all_metrics": m,
    }

# Standard L3 (2 pairs, 500 samples) with the noise note
std = json.loads((ROOT / "experiments/microbenchmark/campaigns/"
                  "c4-08-standard-20261222-151520/pairs/pair01-delta.json")
                 .read_text(encoding="utf-8"))
smoke = json.loads((C1 / "smoke-campaign/pairs/pair01-delta.json")
                   .read_text(encoding="utf-8"))

verdict = {
    "campaign": "c4-08-patch001",
    "candidate_id": "scheduler-patch-001",
    "candidate_identity": "see acceptance-runs/c4-08-patch001/candidate-manifest.json",
    "patch_sha256": "17bf9f960a38adb8be0397669226dc51ceb1d597a0c1b28538e08e0effd0b3f9",
    "base_commit": "01efc7ef781391e744ed08c3292817a773d654e6",
    "decision": "ROLLBACK_NO_GAIN",
    "decision_stage": "final_aggregation",
    "reason_code": "NO_E2E_GAIN",
    "reason_detail": (
        "24/24 L4 arms identity_ok (scheduler caafaae5 + "
        "kv_cache_coordinator 702ceb15 on ap arms); best hard-metric "
        "delta %.3f%% (E2 p99_ttft_ms) and best output_throughput %.3f%% "
        "(E2) are far below the 5%% acceptance threshold and within A/A "
        "noise. L3 standard 2-pair results are contaminated by a "
        "pair02 baseline-arm stall (S1 baseline 89452ns vs 72502ns in "
        "pair01) and show sign-mixed +-5..19%% values that cannot be "
        "attributed to this <2%%-ceiling patch. Smoke pairs within noise. "
        "No correctness failure (9 targeted tests, 46 upstream tests, "
        "L2 Golden S1-S6 x100 0 invalid). Accept criterion not met; "
        "rollback candidate, keep all evidence." % (
            max(v["best_hard_delta_pct"] for v in per_load.values()),
            max(v["output_throughput_pct"] for v in per_load.values()))),
    "consumed_evidence": ["candidate_identity", "build", "unit_tests",
                          "correctness", "microbenchmark", "e2e"],
    "missing_evidence": [],
    "skipped_stages": [],
    "l1": {"upstream_tests": 46, "passed": True,
           "targeted_tests": 9, "targeted_passed": True},
    "l2": {"golden_scenarios": 6, "samples_per_scenario": 100,
           "invalid_samples": 0, "passed": True},
    "l3": {"preset": "standard", "pairs": 2, "samples": 500,
           "contaminated": True,
           "contamination_note": "pair02 baseline arm stall (S1 89452 vs 72502 ns, S2 207839 vs 157458 ns); sign-mixed deltas not attributable to C1"},
    "l4": {"loads": 4, "pairs_per_load": 3, "total_arms": 24,
           "identity_ok_arms": sum(1 for d in arms.values() if d.get("identity_ok")),
           "per_load": per_load},
    "policy_threshold_min_e2e_gain_pct": 5.0,
    "contaminated_samples": ["l3-standard pair02 baseline arm (preserved, not dropped)"],
}
(ACC / "verdict.json").write_text(
    json.dumps(verdict, indent=2, allow_nan=False) + "\n", encoding="utf-8")

lines = ["# C4-08 C1 (scheduler-patch-001) Formal Verdict", "",
         "**decision: %s** (stage=%s, reason=%s)" %
         (verdict["decision"], verdict["decision_stage"], verdict["reason_code"]),
         "", verdict["reason_detail"], "",
         "## L4 per-load improvement (3 pairs each, 24/24 identity_ok)", ""]
for k, v in per_load.items():
    lines.append("- %s: output_throughput %+.3f%%, best hard delta %.3f%%" %
                 (k, v["output_throughput_pct"], v["best_hard_delta_pct"]))
lines += ["", "## Evidence", "- consumed: " + ", ".join(verdict["consumed_evidence"]),
          "- missing: none; skipped: none",
          "- L3 contamination: pair02 baseline arm stall, preserved"]
(ACC / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(json.dumps({"decision": verdict["decision"],
                  "identity_ok": verdict["l4"]["identity_ok_arms"],
                  "per_load": {k: {"throughput": v["output_throughput_pct"],
                                   "best_hard": v["best_hard_delta_pct"]}
                               for k, v in per_load.items()}}, indent=2))

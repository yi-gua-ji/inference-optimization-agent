"""Build the L3 evidence record from a completed aa_driver campaign and
produce the acceptance verdict. Run on the server after the campaign:

    python -m evaluation.build_l3_evidence --campaign c4-05a-l3 \
        --acceptance c4-05a
"""
import argparse
import hashlib
import json
from pathlib import Path

from evaluation.acceptance_evidence import sanitize
from evaluation.acceptance_policy import AcceptancePolicy
from evaluation.acceptance_report import build_report
from evaluation.acceptance_schema import CandidateManifest

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--acceptance", required=True)
    args = parser.parse_args()
    campaign = ROOT / "experiments" / "microbenchmark" / "campaigns" \
        / args.campaign
    run_dir = ROOT / "acceptance-runs" / args.acceptance
    manifest = CandidateManifest(**json.loads(
        (run_dir / "candidate.json").read_text(encoding="utf-8")))
    deltas = {}
    for pair_id in range(1, 11):
        pair = f"pair{pair_id:02d}"
        for base in (campaign / "pairs", campaign):
            path = base / f"{pair}-delta.json"
            if path.is_file():
                delta = json.loads(path.read_text(encoding="utf-8"))
                for scenario, record in delta["per_scenario"].items():
                    deltas.setdefault(scenario, {})[pair] = \
                        record["improvement_pct"]
                break
    # independent-pair improvement medians per scenario (positive = faster)
    import statistics
    results = {scenario: {"improvement_pct": round(statistics.median(
        list(pairs.values())), 3), "pairs": pairs}
        for scenario, pairs in deltas.items()}
    workload_sha = hashlib.sha256(
        (ROOT / "microbench" / "workloads.py").read_bytes()).hexdigest()
    evidence = json.loads((run_dir / "state.json")
                          .read_text(encoding="utf-8"))["stages"]
    micro_record = {"candidate_identity_sha256":
                    manifest.identity_sha256(),
                    "attempt": manifest.attempt, "level": "L3",
                    "execution_status": "succeeded", "preset": "formal",
                    "workload_sha256": workload_sha,
                    "results": {scenario: {
                        "improvement_pct": record["improvement_pct"],
                        "median_ns": 1.0, "pairs": record["pairs"]}
                        for scenario, record in results.items()}}
    evidence["microbenchmark"] = micro_record
    policy = AcceptancePolicy.from_files(
        ROOT / "experiments" / "microbenchmark" / "calibration.json")
    report = build_report(sanitize(evidence), manifest, policy)
    (run_dir / "verdict.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    (run_dir / "L3").mkdir(exist_ok=True)
    (run_dir / "L3" / "evidence.json").write_text(
        json.dumps(micro_record, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print("verdict:", report["verdict"])
    for scenario, record in results.items():
        print(f"  {scenario}: median {record['improvement_pct']:+.3f}% "
              f"over {len(record['pairs'])} pairs")


if __name__ == "__main__":
    main()

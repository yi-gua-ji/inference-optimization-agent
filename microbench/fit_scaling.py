"""Commit 4.3: fit the H1 scaling model T_schedule = alpha + beta*N from
the campaign batch medians (S1-S4), per process and pooled, and record the
S4/S5/S6 fixed-token-budget comparisons.

    python -m microbench.fit_scaling \
        --campaign experiments/microbenchmark/campaigns/c3-aa-offtimed-v1
"""
import argparse
import json
import statistics
from pathlib import Path


def least_squares(points):
    n = len(points)
    sum_x = sum(x for x, _ in points)
    sum_y = sum(y for _, y in points)
    sum_xx = sum(x * x for x, _ in points)
    sum_xy = sum(x * y for x, y in points)
    denominator = n * sum_xx - sum_x * sum_x
    beta = (n * sum_xy - sum_x * sum_y) / denominator
    alpha = (sum_y - beta * sum_x) / n
    mean_y = sum_y / n
    ss_tot = sum((y - mean_y) ** 2 for _, y in points)
    ss_res = sum((y - (alpha + beta * x)) ** 2 for x, y in points)
    r2 = 1 - ss_res / ss_tot if ss_tot else 1.0
    return alpha, beta, r2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    args = parser.parse_args()
    campaign = Path(args.campaign)
    batches = {}
    for summary_path in sorted(campaign.glob("summary-*.json")):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        batch_id = summary["batch_id"]
        batches[batch_id] = {scenario: record["stats"]["median_ns"] / 1000
                             for scenario, record in
                             summary["results"].items()}
    request_counts = {"S1": 1, "S2": 8, "S3": 32, "S4": 64}
    pooled = [(request_counts[s], batch_medians[s])
              for batch_medians in batches.values()
              for s in request_counts]
    pooled_fit = least_squares(pooled)
    per_batch = {batch_id: least_squares(
        [(request_counts[s], batch_medians[s]) for s in request_counts])
        for batch_id, batch_medians in batches.items()}
    alphas = [fit[0] for fit in per_batch.values()]
    betas = [fit[1] for fit in per_batch.values()]
    r2s = [fit[2] for fit in per_batch.values()]
    model = {
        "model": "T_schedule_us = alpha + beta * N_scheduled",
        "pooled": {"alpha_us": round(pooled_fit[0], 3),
                   "beta_us_per_request": round(pooled_fit[1], 4),
                   "r2": round(pooled_fit[2], 6),
                   "predictions_us": {str(n): round(pooled_fit[0] +
                       pooled_fit[1] * n, 2) for n in
                       (1, 8, 32, 64)}},
        "per_process_spread": {
            "alpha_us": {"min": round(min(alphas), 2),
                         "median": round(statistics.median(alphas), 2),
                         "max": round(max(alphas), 2)},
            "beta_us_per_request": {"min": round(min(betas), 4),
                                    "median": round(statistics.median(betas), 4),
                                    "max": round(max(betas), 4)},
            "r2": {"min": round(min(r2s), 6),
                   "median": round(statistics.median(r2s), 6),
                   "max": round(max(r2s), 6)},
            "processes": len(per_batch)},
        "fixed_token_budget_comparisons": {}}
    # S4/S5/S6 comparisons inside each of the 20 processes
    s4_s5, s4_s6 = [], []
    for batch_medians in batches.values():
        if all(s in batch_medians for s in ("S4", "S5", "S6")):
            s4_s5.append((batch_medians["S5"] - batch_medians["S4"])
                         / batch_medians["S4"] * 100)
            s4_s6.append((batch_medians["S6"] - batch_medians["S4"])
                         / batch_medians["S4"] * 100)
    model["fixed_token_budget_comparisons"] = {
        "S5_vs_S4_latency_change_pct": {
            "min": round(min(s4_s5), 3), "median": round(statistics.median(s4_s5), 3),
            "max": round(max(s4_s5), 3), "processes": len(s4_s5)},
        "S6_vs_S4_latency_change_pct": {
            "min": round(min(s4_s6), 3), "median": round(statistics.median(s4_s6), 3),
            "max": round(max(s4_s6), 3), "processes": len(s4_s6)}}
    out = Path("experiments/microbenchmark/scaling-model.json")
    out.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(model["pooled"]))
    print(json.dumps(model["fixed_token_budget_comparisons"]))
    print("written", out)


if __name__ == "__main__":
    main()

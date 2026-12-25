"""Compare C-6 / Phase E arms from real per-task evaluation.json artifacts.

Produces paired pass/score/cost deltas with bootstrap 95% CI and explicit
small-sample caveats. No hardcoded outcomes; no significance claim without
paired evidence.
"""
import json
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "agent-runs" / "c6-eval"
ARMS = ("c6-flash-base-v2", "phase-e-memory-on-v2", "phase-e-skills-on-v2")
COST_KEYS = ("llm_calls", "tool_calls", "input_tokens", "output_tokens",
             "elapsed_seconds")


def load_arm(arm):
    folder = OUT / arm
    rows = {}
    for path in sorted(folder.glob("*/r01/evaluation.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        rows[d["task_id"]] = d
    summary = json.loads((folder / "ARM_RESULTS.json").read_text(encoding="utf-8")) \
        if (folder / "ARM_RESULTS.json").is_file() else {}
    return rows, summary


def boot_ci(values, n=4000, seed=42):
    if not values:
        return None
    rng = random.Random(seed)
    samples = [statistics.median(rng.choices(values, k=len(values)))
               for _ in range(n)]
    samples.sort()
    return [round(samples[int(0.025 * n)], 3),
            round(samples[int(0.975 * n)], 3)]


def main():
    data = {arm: load_arm(arm) for arm in ARMS}
    base_rows, base_sum = data[ARMS[0]]
    task_ids = sorted(base_rows)
    report = {
        "arms": {}, "pairs_vs_base": {}, "task_ids": task_ids,
        "sample_size_note": ("n=15 frozen tasks (10 dev + 5 held_out); "
                             "paired descriptive deltas only, not a "
                             "high-power significance test"),
    }
    for arm in ARMS:
        rows, summary = data[arm]
        report["arms"][arm] = {
            "passed": summary.get("passed"),
            "tasks": summary.get("tasks"),
            "pass_rate_pct": summary.get("pass_rate_pct"),
            "mean_score": summary.get("mean_score"),
            "cost": summary.get("cost"),
            "by_group": summary.get("by_group"),
            "completed_tasks": len(rows),
        }
        if arm == ARMS[0]:
            continue
        paired = sorted(set(base_rows) & set(rows))
        score_deltas = [rows[t]["evaluation"]["score"] -
                        base_rows[t]["evaluation"]["score"] for t in paired]
        gains = [t for t in paired
                 if rows[t]["evaluation"]["evaluation_status"] == "passed"
                 and base_rows[t]["evaluation"]["evaluation_status"] != "passed"]
        losses = [t for t in paired
                  if rows[t]["evaluation"]["evaluation_status"] != "passed"
                  and base_rows[t]["evaluation"]["evaluation_status"] == "passed"]
        cost_deltas = {}
        for key in COST_KEYS:
            vals = [(rows[t]["cost"].get(key) or 0) -
                    (base_rows[t]["cost"].get(key) or 0) for t in paired]
            cost_deltas[key] = {
                "mean_delta": round(statistics.mean(vals), 2) if vals else None,
                "median_delta": round(statistics.median(vals), 2) if vals else None,
                "bootstrap_ci95_median": boot_ci(vals),
            }
        report["pairs_vs_base"][arm] = {
            "paired_tasks": len(paired),
            "base_passed": sum(1 for t in paired
                               if base_rows[t]["evaluation"]["evaluation_status"]
                               == "passed"),
            "arm_passed": sum(1 for t in paired
                              if rows[t]["evaluation"]["evaluation_status"]
                              == "passed"),
            "gained_tasks": gains, "lost_tasks": losses,
            "score_delta_mean": round(statistics.mean(score_deltas), 2)
            if score_deltas else None,
            "score_delta_median": round(statistics.median(score_deltas), 2)
            if score_deltas else None,
            "score_delta_bootstrap_ci95_median": boot_ci(score_deltas),
            "cost_deltas": cost_deltas,
        }
    (OUT / "PHASE_E_COMPARISON.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    lines = ["# C-6 / Phase E 配对评测结果", "",
             f"- 样本：{len(task_ids)} 个冻结任务（10 dev + 5 held_out）；"
             "配对描述性统计，不作高功效显著性宣称", "",
             "| arm | memory | skills | passed | pass_rate% | mean_score | "
             "mean_llm | mean_tools | mean_in_tok | mean_wall_s |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        a = report["arms"][arm]
        c = a["cost"] or {}
        lines.append(
            f"| {arm} | {'on' if 'memory-on' in arm or 'skills-on' in arm else 'off'} "
            f"| {'context' if 'skills-on' in arm else 'none'} | "
            f"{a['passed']}/{a['tasks']} | {a['pass_rate_pct']} | "
            f"{a['mean_score']} | {(c.get('llm_calls') or {}).get('mean')} | "
            f"{(c.get('tool_calls') or {}).get('mean')} | "
            f"{(c.get('input_tokens') or {}).get('mean')} | "
            f"{(c.get('elapsed_seconds') or {}).get('mean')} |")
    lines += ["", "## 与 C-6 基线的逐任务配对差异", "",
              "| arm | paired | gained | lost | score Δ mean | "
              "score Δ median [CI95] | Δllm_calls | Δinput_tokens |",
              "|---|---:|---|---|---:|---|---:|---:|"]
    for arm, p in report["pairs_vs_base"].items():
        cd = p["cost_deltas"]
        lines.append(
            f"| {arm} | {p['paired_tasks']} | "
            f"{','.join(p['gained_tasks']) or '-'} | "
            f"{','.join(p['lost_tasks']) or '-'} | "
            f"{p['score_delta_mean']} | "
            f"{p['score_delta_median']} {p['score_delta_bootstrap_ci95_median']} | "
            f"{cd['llm_calls']['mean_delta']} | "
            f"{cd['input_tokens']['mean_delta']} |")
    lines += ["", "## 逐任务明细", "",
              "| task | kind | dataset | " +
              " | ".join(f"{a} eval / score" for a in ARMS) + " |",
              "|---|---|---|" + "---|---" * len(ARMS) + "|"]
    for tid in task_ids:
        cells = []
        for arm in ARMS:
            d = data[arm][0].get(tid)
            cells.append(f"{d['evaluation']['evaluation_status'] if d else 'missing'}"
                         f" / {d['evaluation']['score'] if d else '-'}")
        t = base_rows[tid]
        lines.append(f"| {tid} | {t['kind']} | {t['dataset']} | " +
                     " | ".join(cells) + " |")
    (OUT / "PHASE_E_COMPARISON.md").write_text("\n".join(lines) + "\n",
                                               encoding="utf-8")
    print(json.dumps({a: {"passed": report["arms"][a]["passed"],
                          "tasks": report["arms"][a]["tasks"]}
                      for a in ARMS}, ensure_ascii=False))


if __name__ == "__main__":
    main()

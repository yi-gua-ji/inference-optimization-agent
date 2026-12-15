"""Score memory retrieval quality against a curated query set.

Every query lists the experiences it should recall; six negative queries list
no expectations and count as correct when nothing above the relevance floor
is returned. These are engineering acceptance targets only (Hit@1 >= 0.8,
Hit@3 >= 0.9, MRR >= 0.85); generalization is evaluated in Phase E.
"""
import argparse
import json
from pathlib import Path

from agent.memory.retrieval import search
from agent.memory.store import ExperienceStore

NEGATIVE_FLOOR = 0.5


def evaluate(store, queries):
    hits_at_1, hits_at_3, reciprocal_ranks, negatives = [], [], [], []
    for entry in queries:
        results = search(store, entry["query"], top_k=5)
        returned = [item["experience_id"] for item in results]
        expected = entry.get("expected") or []
        if not expected:
            top_score = results[0]["score"] if results else 0.0
            negatives.append(top_score < NEGATIVE_FLOOR)
            continue
        ranks = [returned.index(exp_id) + 1 for exp_id in expected if exp_id in returned]
        hits_at_1.append(bool(ranks and min(ranks) == 1))
        hits_at_3.append(bool(ranks and min(ranks) <= 3))
        reciprocal_ranks.append(1.0 / min(ranks) if ranks else 0.0)
    return {
        "queries": len(queries),
        "relevant_queries": len(hits_at_1),
        "negative_queries": len(negatives),
        "hit_at_1": round(sum(hits_at_1) / len(hits_at_1), 4) if hits_at_1 else None,
        "hit_at_3": round(sum(hits_at_3) / len(hits_at_3), 4) if hits_at_3 else None,
        "mrr": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4) if reciprocal_ranks else None,
        "negative_precision": (round(sum(negatives) / len(negatives), 4)
                               if negatives else None),
        "targets": {"hit_at_1": 0.8, "hit_at_3": 0.9, "mrr": 0.85},
        "passed": (hits_at_1 and sum(hits_at_1) / len(hits_at_1) >= 0.8
                   and sum(hits_at_3) / len(hits_at_3) >= 0.9
                   and sum(reciprocal_ranks) / len(reciprocal_ranks) >= 0.85
                   and negatives and all(negatives)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    store = ExperienceStore(args.db)
    try:
        queries = json.loads(args.queries.read_text(encoding="utf-8-sig"))
        report = evaluate(store, queries)
    finally:
        store.close()
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()

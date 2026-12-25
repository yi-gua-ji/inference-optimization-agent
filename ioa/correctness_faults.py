"""Measure detection of six controlled faults without touching captured data."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from ioa.correctness import compare_records, read_jsonl


def inject(directory, tolerance):
    meta = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    ids = meta["case_ids"]
    reference = {row["id"]: row for row in read_jsonl(directory / "requests.jsonl")}
    first = next(key for key in ids if len(reference[key]["token_ids"]) >= 2)
    other = next(key for key in ids if reference[key]["token_ids"] != reference[first]["token_ids"])
    findings = {}
    for fault in ("truncate", "replace_token", "lost_request", "early_stop", "logprob", "swapped_outputs"):
        modified = deepcopy(reference)
        row = modified[first]
        if fault == "truncate":
            row["token_ids"].pop()
            row["logprobs"].pop()
        elif fault == "replace_token":
            row["token_ids"][0] += 1
        elif fault == "lost_request":
            del modified[first]
        elif fault == "early_stop":
            row["finish_reason"] = "stop" if row["finish_reason"] == "length" else "length"
        elif fault == "logprob":
            row["logprobs"][0] -= tolerance + 1
        else:
            for field in ("text", "token_ids", "logprobs", "finish_reason", "stop_reason"):
                row[field], modified[other][field] = modified[other][field], row[field]
        report = compare_records(ids, reference, modified, tolerance)
        findings[fault] = dict(detected=not report["passed"], report=report)
    return findings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--max-logprob-delta", type=float, required=True)
    args = parser.parse_args()
    findings = inject(args.baseline, args.max_logprob_delta)
    print(json.dumps(findings, indent=2, allow_nan=False))
    raise SystemExit(0 if all(row["detected"] for row in findings.values()) else 1)

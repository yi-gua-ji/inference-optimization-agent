"""Collect and compare per-request vLLM regression records."""
import argparse
import hashlib
import json
from itertools import groupby
from math import isfinite
from pathlib import Path


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def collect(dataset, output, model, limit=None, serial=False):
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    cases = read_jsonl(dataset)
    if limit is not None:
        cases = cases[:limit]
    batch_size = 1 if serial else 10
    config = dict(dtype="bfloat16", max_model_len=2048, seed=42, enforce_eager=True,
                  max_num_seqs=batch_size, gpu_memory_utilization=0.85, enable_prefix_caching=True)
    llm = LLM(model=str(model), **config)
    tokenizer = llm.get_tokenizer()
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
                    case_ids=[row["id"] for row in cases], engine=config, vllm=vllm.__version__,
                    torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                    sampling=dict(temperature=0, seed=42, logprobs=1))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with (output / "requests.jsonl").open("x", encoding="utf-8") as stream:
        for _, category in groupby(cases, key=lambda row: row["category"]):
            group = list(category)
            for offset in range(0, len(group), batch_size):
                batch = group[offset:offset + batch_size]
                prompts = [
                    tokenizer.apply_chat_template(row["messages"], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
                    if "messages" in row else row["prompt"] for row in batch
                ]
                ids = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in prompts]
                params = [SamplingParams(max_tokens=row["max_tokens"], stop=row.get("stop"),
                                         **manifest["sampling"]) for row in batch]
                results = llm.generate([{"prompt_token_ids": tokens} for tokens in ids], params,
                                       use_tqdm=False)
                for row, tokens, request in zip(batch, ids, results, strict=True):
                    if request.prompt_token_ids != tokens or not request.finished:
                        raise RuntimeError(f"Unexpected response for {row['id']}")
                    answer = request.outputs[0]
                    record = dict(id=row["id"], category=row["category"], max_tokens=row["max_tokens"],
                                  prompt_token_ids=tokens, text=answer.text,
                                  token_ids=list(answer.token_ids), finish_reason=answer.finish_reason,
                                  stop_reason=answer.stop_reason,
                                  logprobs=[step[token].logprob for token, step in
                                            zip(answer.token_ids, answer.logprobs, strict=True)])
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()


def run_correctness(baseline_dir, candidate_dir, max_logprob_delta, max_token_mismatches=0):
    def load(folder):
        meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        rows = read_jsonl(folder / "requests.jsonl")
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate IDs in {folder}")
        return meta, {row["id"]: row for row in rows}

    expected, before = load(baseline_dir)
    actual, after = load(candidate_dir)
    if expected != actual:
        raise ValueError("Dataset or execution configuration differs")
    return compare_records(expected["case_ids"], before, after,
                           max_logprob_delta, max_token_mismatches)


def compare_records(ids, before, after, max_logprob_delta, max_token_mismatches=0):
    failures, token_differences = [], []
    worst = 0.0
    if (not ids or not isfinite(max_logprob_delta) or max_logprob_delta < 0
            or max_token_mismatches < 0):
        raise ValueError("Invalid acceptance settings")
    for key in sorted(set(before).union(after) - set(ids)):
        failures.append({"id": key, "checks": ["unexpected_request"]})
    for key in ids:
        left, right = before.get(key), after.get(key)
        if left is None or right is None:
            failures.append({"id": key, "checks": ["missing_request"]})
            continue
        checks = [name for name in ("prompt_token_ids", "category", "max_tokens", "finish_reason",
                                    "stop_reason") if left[name] != right[name]]
        a, b = left["token_ids"], right["token_ids"]
        for row in (left, right):
            if (not 0 <= len(row["token_ids"]) <= row["max_tokens"]
                    or len(row["logprobs"]) != len(row["token_ids"])
                    or row["finish_reason"] not in ("stop", "length")
                    or (row["finish_reason"] == "length" and len(row["token_ids"]) != row["max_tokens"])
                    or not all(isfinite(value) for value in row["logprobs"])):
                checks.append("invalid_output")
        if a != b:
            first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            token_differences.append(dict(id=key, first_different_token_index=first))
        else:
            if left["text"] != right["text"]:
                checks.append("text")
            delta = max((abs(x - y) for x, y in zip(left["logprobs"], right["logprobs"])), default=0.)
            worst = max(worst, delta)
            if delta > max_logprob_delta:
                checks.append("logprobs")
        if checks:
            failures.append({"id": key, "checks": sorted(set(checks))})
    return dict(passed=not failures and len(token_differences) <= max_token_mismatches,
                samples=len(ids), token_mismatch_requests=len(token_differences),
                max_matched_logprob_delta=worst, failures=failures, token_differences=token_differences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    capture = sub.add_parser("collect")
    for arg in ("dataset", "output", "model"):
        capture.add_argument(f"--{arg}", required=True, type=Path)
    capture.add_argument("--limit", type=int)
    capture.add_argument("--serial", action="store_true")
    compare = sub.add_parser("compare")
    compare.add_argument("baseline", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("--max-logprob-delta", type=float, required=True)
    compare.add_argument("--max-token-mismatches", type=int, default=0)
    args = parser.parse_args()
    if args.command == "collect":
        collect(args.dataset, args.output, args.model, args.limit, args.serial)
    else:
        result = run_correctness(args.baseline, args.candidate, args.max_logprob_delta,
                                 args.max_token_mismatches)
        print(json.dumps(result, indent=2, allow_nan=False))
        raise SystemExit(0 if result["passed"] else 1)

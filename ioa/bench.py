"""Run a fixed workload against a private local vLLM process."""
import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import signal
import socket
import statistics
import subprocess
import tempfile
import time
import urllib.request
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

METRICS = ["request_throughput", "output_throughput"] + [
    f"p{p}_{name}_ms" for name in ("ttft", "tpot", "e2el") for p in (50, 95, 99)
]


def commands(c):
    for key in ("input_len", "output_len", "requests", "concurrency", "repeats", "port", "seed"):
        if type(c[key]) is not int or c[key] < (0 if key == "seed" else 1):
            raise ValueError(key)
    max_model_len = c.get("max_model_len", 1024)
    if type(max_model_len) is not int or max_model_len < 1:
        raise ValueError("max_model_len")
    if c["output_len"] < 2 or c["input_len"] + c["output_len"] > max_model_len:
        raise ValueError("Need >=2 output tokens and total tokens within max_model_len")
    if c["port"] > 65535 or c["concurrency"] > c["requests"]:
        raise ValueError("Invalid port or concurrency")
    gpu_memory_utilization = c.get("gpu_memory_utilization", 0.55)
    if type(gpu_memory_utilization) not in (float, int) or not 0 < gpu_memory_utilization <= 1:
        raise ValueError("gpu_memory_utilization must be in (0, 1]")
    model = str(Path(c["model"]).expanduser().resolve())
    addr = ["--host", "127.0.0.1", "--port", str(c["port"])]
    server = ["vllm", "serve", model, *addr, "--max-model-len", str(max_model_len),
              "--gpu-memory-utilization", str(gpu_memory_utilization), "--enforce-eager",
              "--no-enable-prefix-caching", "--seed", str(c["seed"])]
    client = ["vllm", "bench", "serve", *addr, "--model", model,
              "--dataset-name", "custom", "--dataset-path", "workload.jsonl",
              "--seed", str(c["seed"]), "--custom-skip-chat-template",
              "--custom-output-len", str(c["output_len"]), "--ignore-eos",
              "--max-concurrency", str(c["concurrency"]), "--num-prompts", str(c["requests"]),
              "--percentile-metrics", "ttft,tpot,e2el", "--metric-percentiles", "50,95,99",
              "--save-result", "--save-detailed"]
    return server, client


def summarize(c, rows, expected_inputs=None):
    if len(rows) != c["repeats"]:
        raise ValueError("Missing runs")
    inputs = [row["total_input_tokens"] for row in rows]
    if len(set(inputs)) != 1 or type(inputs[0]) is not int or inputs[0] <= 0:
        raise ValueError("Inconsistent input token counts")
    for r in rows:
        if (r["completed"] != c["requests"] or r.get("failed", 0)
                or r["total_output_tokens"] != c["requests"] * c["output_len"]):
            raise ValueError("Incomplete workload")
        if expected_inputs is not None and (
            sorted(r["input_lens"]) != sorted(expected_inputs)
            or r["total_input_tokens"] != sum(expected_inputs)
            or r["output_lens"] != [c["output_len"]] * c["requests"]
        ):
            raise ValueError("Measured request lengths differ from the fixed workload")
        for k in METRICS:
            if type(r[k]) not in (float, int) or not math.isfinite(r[k]) or r[k] <= 0:
                raise ValueError(k)
    return {k: statistics.median(r[k] for r in rows) for k in METRICS}


@contextmanager
def sampling(path):
    fields = ("timestamp,index,memory.used,utilization.gpu,temperature.gpu,"
              "clocks.sm,clocks.mem,power.draw,pstate")
    with path.open("w") as out:
        proc = subprocess.Popen(["nvidia-smi", "--query-gpu=" + fields,
                                 "--format=csv", "-lms", "500"], stdout=out)
        try:
            yield
            if proc.poll() is not None:
                raise RuntimeError("GPU sampler exited")
        finally:
            proc.terminate()
            proc.wait()


@contextmanager
def serving(cmd, port, folder, env):
    # A previous run's server can outlive its benchmark by a few seconds; wait
    # for the port instead of failing the whole round.
    deadline = time.monotonic() + 60
    while True:
        with socket.socket() as check:
            check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                check.bind(("127.0.0.1", port))
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"Port {port} is still in use; a previous server has not exited")
                time.sleep(2)
    with (folder / "server.log").open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, env=env)
        try:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited. See {folder}/server.log")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("vLLM startup")
            yield
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8")


def freeze_workload(c, model, path):
    from transformers import AutoTokenizer
    from vllm.benchmarks.datasets import RandomDataset

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    samples = RandomDataset(random_seed=c["seed"]).sample(
        tokenizer, c["requests"], input_len=c["input_len"], output_len=c["output_len"])
    data = "".join(json.dumps({"prompt": s.prompt}) + "\n" for s in samples).encode()
    path.write_bytes(data)
    lengths = [len(tokenizer(s.prompt).input_ids) for s in samples]
    if min(lengths) < 1 or max(lengths) + c["output_len"] > c.get("max_model_len", 1024):
        raise ValueError("Generated workload exceeds the supported context")
    return {"sha256": hashlib.sha256(data).hexdigest(), "input_lengths": lengths}


def run(c, server, client, nvtx=False):
    if platform.system() != "Linux" or not shutil.which("vllm"):
        raise RuntimeError("Activate the Linux vLLM environment first")
    if not (Path(server[2]) / "config.json").is_file():
        raise ValueError(f"No local model config at {server[2]}")
    folder = Path("runs") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    workload = freeze_workload(c, server[2], folder / "workload.jsonl")
    save(folder / "manifest.json", dict(config=c, server=server, client=client,
         workload=workload,
         python=platform.python_version(), vllm=version("vllm"), torch=version("torch"),
         gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                      "--format=csv"], text=True)))
    rows = []
    # Short Linux temp paths accommodate Unix sockets; this WSL filesystem lives on D:.
    with tempfile.TemporaryDirectory(prefix="ioa-") as tmp, serving(
        server, c["port"], folder, os.environ | {"TMPDIR": tmp}
    ):
        client = client.copy()
        client[client.index("--dataset-path") + 1] = str(folder / "workload.jsonl")
        for i in range(c["repeats"] + 1):
            name = f"run-{i}" if i else "warmup"
            cmd = client + ["--result-dir", str(folder), "--result-filename", name + ".json"]
            marker = nullcontext()
            if nvtx:
                from torch.cuda import nvtx as cuda_nvtx
                marker = cuda_nvtx.range(f"ioa-benchmark:{name}")
            with sampling(folder / (name + ".csv")), (folder / (name + ".log")).open("w") as log, marker:
                subprocess.run(cmd, timeout=600, check=True, stdout=log, stderr=subprocess.STDOUT,
                               env=os.environ | {"TMPDIR": tmp})
            row = json.loads((folder / (name + ".json")).read_text())
            summarize(dict(c, repeats=1), [row], workload["input_lengths"])
            if i:
                rows.append(row)
    result = summarize(c, rows, workload["input_lengths"])
    save(folder / "median.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/smoke.json")
    parser.add_argument("--model", help="Override the local model directory")
    parser.add_argument("--input-len", type=int, help="Override the target input token count")
    parser.add_argument("--max-model-len", type=int, help="Override the served context length cap")
    parser.add_argument("--num-requests", type=int, help="Override the number of benchmark requests")
    parser.add_argument("--concurrency", type=int, help="Override the concurrency limit")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--nvtx", action="store_true", help="Mark benchmark rounds in an Nsight trace")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    for key in ("model", "input_len", "concurrency"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.num_requests is not None:
        config["requests"] = args.num_requests
    if args.max_model_len is not None:
        config["max_model_len"] = args.max_model_len
    else:
        config.setdefault("max_model_len", 1024)
    cmds = commands(config)
    if args.plan:
        print(json.dumps(cmds, indent=2))
    else:
        run(config, *cmds, nvtx=args.nvtx)


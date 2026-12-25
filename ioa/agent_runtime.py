"""Execute a benchmark tool in a local GPU container and persist its task trace."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from ioa.bench import commands
from ioa.compare import load_run

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = "python:3.10-slim"


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Trace:
    def __init__(self, folder):
        self.path = folder / "trace.jsonl"

    def record(self, state, event, **data):
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"time": utc(), "state": state, "event": event, **data}) + "\n")


def mount(source, target, readonly=True):
    return ["--mount", f"type=bind,src={source},dst={target}" + (",readonly" if readonly else "")]


def container_options(name, gpu, uid, gid, pythonpath):
    return [
        "docker", "run", "--rm", "--pull", "never", "--name", name, "--init",
        "--gpus", f"device={gpu}", "--network", "none", "--read-only",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--user", f"{uid}:{gid}", "--cpus", "4", "--memory", "12g",
        "--pids-limit", "512", "--shm-size", "1g", "--tmpfs", "/tmp:rw,exec,mode=1777,size=2g",
        "--env", "HF_HUB_OFFLINE=1", "--env", "HOME=/tmp", "--env", "USER=ioa",
        "--env", "PYTHONDONTWRITEBYTECODE=1", "--env", f"PYTHONPATH={pythonpath}",
        "--env", "PATH=/tool:/usr/local/bin:/usr/bin:/bin",
    ]


def benchmark_command(name, image, gpu, uid, gid, task_dir, deps, model):
    return [
        *container_options(name, gpu, uid, gid, "/deps"),
        *mount(task_dir / "inputs", "/tool"),
        *mount(deps, "/deps"), *mount(model, "/model"),
        *mount(task_dir / "artifacts", "/job/runs", readonly=False),
        "--workdir", "/job", image, "python", "/tool/bench.py", "--config", "/tool/config.json",
    ]


def stop_container(name):
    try:
        removed = subprocess.run(["docker", "rm", "-f", name], timeout=15, text=True,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if removed.returncode and "No such container" not in removed.stdout:
            return removed.stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return str(exc)
    return None


def run_benchmark(args, folder, trace):
    started = time.monotonic()
    name = f"ioa-{folder.name}"
    log = folder / "benchmark.log"
    status = "failed"
    exit_code = None
    failure = None
    result = None
    cleanup = None
    launched = False
    try:
        model = args.model_dir.expanduser().resolve(strict=True)
        deps = args.site_packages.expanduser().resolve(strict=True)
        if not (model / "config.json").is_file() or not (deps / "vllm").is_dir():
            raise ValueError("Expected a local model and a vLLM site-packages directory")
        config = json.loads(args.config.read_text(encoding="utf-8-sig"))
        config["model"] = "/model"
        commands(config)
        inputs = folder / "inputs"
        inputs.mkdir()
        (folder / "artifacts").mkdir()
        bench = inputs / "bench.py"
        shutil.copyfile(ROOT / "ioa" / "bench.py", bench)
        (inputs / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        launcher = inputs / "vllm"
        launcher.write_text(
            "#!/usr/bin/env python3\nfrom vllm.entrypoints.cli.main import main\n"
            "if __name__ == '__main__':\n    raise SystemExit(main())\n",
            encoding="utf-8", newline="\n"
        )
        launcher.chmod(0o755)
        image = subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", args.image],
            text=True, stderr=subprocess.STDOUT, timeout=10,
        ).strip()
        cmd = benchmark_command(name, image, args.gpu, os.getuid(), os.getgid(), folder, deps, model)
        trace.record("Baseline", "tool_started", tool="run_benchmark", command=cmd,
                     config=config, image_id=image, timeout_seconds=args.timeout,
                     benchmark_sha256=hashlib.sha256(bench.read_bytes()).hexdigest(),
                     log=log.name)
        with log.open("wb") as stream:
            launched = True
            process = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                     timeout=args.timeout)
        exit_code = process.returncode
        if exit_code:
            raise RuntimeError(f"Container exited with code {exit_code}. See {log.name}")
        runs = sorted((folder / "artifacts").glob("*/median.json"))
        if len(runs) != 1:
            raise ValueError("Expected one completed benchmark summary")
        load_run(runs[0].parent)
        result = runs[0].relative_to(folder).as_posix()
        status = "succeeded"
    except subprocess.TimeoutExpired as exc:
        status, failure = "timed_out", f"Command exceeded {exc.timeout:.3g} seconds"
    except subprocess.CalledProcessError as exc:
        failure = (exc.stdout or str(exc)).strip()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        failure = str(exc)
    except KeyboardInterrupt:
        status, failure = "cancelled", "Interrupted by operator"
    finally:
        if launched and exit_code is None:
            cleanup = stop_container(name)
        trace.record("Baseline", "tool_finished", tool="run_benchmark", status=status,
                     duration_seconds=round(time.monotonic() - started, 3), exit_code=exit_code,
                     failure=failure, cleanup_error=cleanup, result=result,
                     log=log.name if log.exists() else None)
    return status, result, failure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "smoke-4090.json")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path, required=True)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--output", type=Path, default=ROOT / "agent-runs")
    args = parser.parse_args()
    if os.name != "posix" or args.gpu < 0 or args.timeout < 1:
        parser.error("Requires a Linux Docker host, non-negative GPU and positive timeout")
    folder = args.output.resolve() / uuid4().hex
    folder.mkdir(parents=True)
    trace = Trace(folder)
    trace.record("Task", "started", task_id=folder.name, workflow="benchmark")
    trace.record("Plan", "selected", tools=["run_benchmark"], config_path=str(args.config.resolve()),
                 model_dir=str(args.model_dir), gpu=args.gpu)
    print(folder, flush=True)
    status, result, failure = run_benchmark(args, folder, trace)
    trace.record("Report", "finished", status=status, result=result, failure=failure)
    print(json.dumps({"status": status, "result": result, "failure": failure}))
    return 0 if status == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())

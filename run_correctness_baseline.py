"""Run the regression baseline in the existing isolated GPU environment."""
import argparse
import os
import subprocess
from pathlib import Path

from agent_runtime import ROOT, Trace, container_options, mount, stop_container


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--serial", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True)
    trace = Trace(output)
    image = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", "python:3.10-slim"], text=True
    ).strip()
    for i in range(1, (1 if args.pilot else 3) + 1):
        folder = output / f"run-{i}"
        folder.mkdir()
        name = f"ioa-correctness-{output.name}-{i}"
        command = [
            *container_options(name, 0, os.getuid(), os.getgid(), "/deps"),
            "--env", "TORCHDYNAMO_DISABLE=1",
            *mount(ROOT / "correctness.py", "/tool/correctness.py"),
            *mount(ROOT / "experiments/correctness/cases.jsonl", "/input/cases.jsonl"),
            *mount(ROOT / ".venv/lib/python3.10/site-packages", "/deps"),
            *mount(ROOT / "models/Qwen3-8B", "/model"),
            *mount(folder, "/results", readonly=False),
            image, "python", "/tool/correctness.py", "collect",
            "--dataset", "/input/cases.jsonl", "--output", "/results", "--model", "/model",
        ]
        if args.pilot:
            command.extend(["--limit", "4"])
        if args.serial:
            command.append("--serial")
        trace.record("Correctness", "started", run=i, command=command)
        print(folder, flush=True)
        try:
            with (folder / "engine.log").open("wb") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=600, check=True)
        except (subprocess.SubprocessError, OSError, KeyboardInterrupt) as exc:
            trace.record("Correctness", "failed", run=i, error=str(exc), cleanup=stop_container(name))
            raise
        trace.record("Correctness", "finished", run=i, results=f"run-{i}/requests.jsonl")


if __name__ == "__main__":
    main()

"""Collect a one-round Nsight Systems trace of the vLLM benchmark."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from ioa.agent_runtime import ROOT, Trace


def run_profiler(config, output, python=None):
    output.mkdir(parents=True, exist_ok=True)
    trace = Trace(output)
    config_path = output / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    interpreter = python or sys.executable
    command = [
        "nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
        "--wait=all", "--force-overwrite=false", "--output", "capture", interpreter,
        str(ROOT / "ioa" / "bench.py"), "--config", str(config_path), "--nvtx",
    ]
    report = output / "capture.nsys-rep"
    commands = [command, ["nsys", "export", "--type", "sqlite", "--output", "capture.sqlite",
                          report.name]]
    log = output / "profiler.log"
    env = os.environ | {"HF_HUB_OFFLINE": "1",
                        "PATH": str(Path(interpreter).absolute().parent) + os.pathsep
                        + os.environ["PATH"]}
    trace.record("Profile", "started", tool="run_profiler", commands=commands,
                 nsys_version=subprocess.check_output(["nsys", "--version"], text=True).strip(),
                 log=log.name)
    try:
        with log.open("wb") as stream:
            for cmd in commands:
                subprocess.run(cmd, cwd=output, stdout=stream, stderr=subprocess.STDOUT,
                               check=True, timeout=300, env=env)
        for artifact in (report, output / "capture.sqlite"):
            if not artifact.is_file() or not artifact.stat().st_size:
                raise RuntimeError(f"Missing profiler output {artifact}")
    except (subprocess.SubprocessError, OSError, RuntimeError, KeyboardInterrupt) as exc:
        trace.record("Profile", "failed", tool="run_profiler", error=str(exc))
        raise
    trace.record("Profile", "finished", tool="run_profiler", result=report.name,
                 sqlite="capture.sqlite")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "smoke-4090.json")
    parser.add_argument("--input-len", type=int, required=True)
    parser.add_argument("--port", type=int, help="Override the loopback port used by vLLM")
    parser.add_argument("--python", help="Interpreter that owns the vLLM environment")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    config.update(input_len=args.input_len, repeats=1)
    if args.port is not None:
        config["port"] = args.port
    run_profiler(config, args.output.resolve(), python=args.python)

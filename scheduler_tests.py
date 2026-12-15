"""Run upstream vLLM scheduler tests from a pinned source archive."""
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tarfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from uuid import uuid4

from agent_runtime import DEFAULT_IMAGE, ROOT, Trace, container_options, mount, stop_container

REVISION = "01efc7ef781391e744ed08c3292817a773d654e6"
TEST_FILE = "tests/v1/core/test_scheduler.py"
ASYNC_TEST_FILE = "tests/v1/core/test_async_scheduler.py"
SELECTED = (
    "test_add_requests or test_finish_request or test_get_num_unfinished_requests "
    "or test_schedule_concurrent_partial_requests or test_priority_scheduling"
)


def run_inside_container():
    import pytest

    source = Path("/tmp/source")
    source.mkdir()
    with tarfile.open("/input/source.tar.gz", "r:gz") as archive:
        if archive.pax_headers.get("comment") != REVISION:
            raise ValueError("Source archive commit does not match the test baseline")
        archive.extractall(source, filter="data")
    # Use the wheel's generated version file and native extensions. Python source comes first.
    version = importlib.util.spec_from_file_location("vllm._version", "/deps/vllm/_version.py")
    module = importlib.util.module_from_spec(version)
    version.loader.exec_module(module)
    sys.modules["vllm._version"] = module
    sys.path.insert(0, str(source))
    import vllm

    vllm.__path__.append("/deps/vllm")
    from vllm.v1.core.sched import scheduler

    if not Path(scheduler.__file__).is_relative_to(source):
        raise RuntimeError("Scheduler Python code was not imported from the source archive")
    print(f"Scheduler source: {scheduler.__file__}", flush=True)
    tests = [str(source / TEST_FILE)]
    if os.environ["IOA_TEST_SUITE"] == "core":
        tests.append(str(source / ASYNC_TEST_FILE))
    else:
        tests.extend(["-k", SELECTED])
    return pytest.main([*tests, "-q", "-p", "no:cacheprovider", "--junitxml=/results/junit.xml"])


def junit_counts(path):
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    counts = {key: sum(int(suite.get(key, 0)) for suite in suites)
              for key in ("tests", "failures", "errors", "skipped")}
    counts["passed"] = counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"]
    return counts


def run_unit_test(args, folder, trace):
    name = f"ioa-{folder.name}"
    started = time.monotonic()
    launched = False
    exit_code = None
    counts = None
    failure = None
    status = "failed"
    log = folder / "pytest.log"
    try:
        archive = args.source_archive.resolve(strict=True)
        deps = args.site_packages.resolve(strict=True)
        fixtures = args.fixture_cache.resolve(strict=True)
        with tarfile.open(archive, "r:gz") as source:
            if source.pax_headers.get("comment") != REVISION:
                raise ValueError(f"Expected a Git archive of {REVISION}")
        image = subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", args.image],
            text=True, stderr=subprocess.STDOUT, timeout=10,
        ).strip()
        artifacts = folder / "artifacts"
        artifacts.mkdir()
        cmd = [
            *container_options(name, args.gpu, os.getuid(), os.getgid(), "/tool:/deps"),
            "--env", "HF_HUB_CACHE=/fixtures", "--env", "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
            "--env", f"IOA_TEST_SUITE={args.suite}",
            *mount(ROOT / "scheduler_tests.py", "/tool/scheduler_tests.py"),
            *mount(ROOT / "agent_runtime.py", "/tool/agent_runtime.py"),
            *mount(ROOT / "bench.py", "/tool/bench.py"),
            *mount(ROOT / "compare.py", "/tool/compare.py"),
            *mount(archive, "/input/source.tar.gz"), *mount(deps, "/deps"),
            *mount(fixtures, "/fixtures"), *mount(artifacts, "/results", readonly=False),
            "--workdir", "/tmp", image, "python", "/tool/scheduler_tests.py", "--inside-container",
        ]
        fixture_hashes = {p.relative_to(fixtures).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(fixtures.glob("models--*/snapshots/*/*")) if p.is_file()}
        trace.record("Test", "tool_started", tool="run_unit_test", command=cmd, revision=REVISION,
                     archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                     image_id=image, suite=args.suite, fixture_sha256=fixture_hashes,
                     selection=SELECTED if args.suite == "smoke" else None,
                     test_files=[TEST_FILE, ASYNC_TEST_FILE] if args.suite == "core" else [TEST_FILE],
                     timeout_seconds=args.timeout, log=log.name)
        with log.open("wb") as stream:
            launched = True
            process = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, timeout=args.timeout)
        exit_code = process.returncode
        junit = artifacts / "junit.xml"
        counts = junit_counts(junit) if junit.is_file() else None
        if exit_code or not counts or not counts["passed"] or counts["failures"] or counts["errors"]:
            raise RuntimeError(f"pytest exited with code {exit_code}. See {log.name}")
        status = "succeeded"
    except subprocess.TimeoutExpired as exc:
        status, failure = "timed_out", f"Command exceeded {exc.timeout:.3g} seconds"
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError, tarfile.TarError, ET.ParseError) as exc:
        failure = str(exc)
    except KeyboardInterrupt:
        status, failure = "cancelled", "Interrupted by operator"
    cleanup = stop_container(name) if launched and exit_code is None else None
    trace.record("Test", "tool_finished", tool="run_unit_test", status=status,
                 duration_seconds=round(time.monotonic() - started, 3), exit_code=exit_code,
                 counts=counts, failure=failure, cleanup_error=cleanup,
                 result="artifacts/junit.xml" if counts is not None else None,
                 log=log.name if log.exists() else None)
    return {"status": status, "counts": counts, "failure": failure}


def main():
    if sys.argv[1:] == ["--inside-container"]:
        return run_inside_container()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-archive", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path, required=True)
    parser.add_argument("--fixture-cache", type=Path, required=True)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--suite", choices=("smoke", "core"), default="smoke")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--output", type=Path, default=ROOT / "agent-runs")
    args = parser.parse_args()
    if os.name != "posix" or args.gpu < 0 or args.timeout < 1:
        parser.error("Requires a Linux Docker host, non-negative GPU and positive timeout")
    folder = args.output.resolve() / uuid4().hex
    folder.mkdir(parents=True)
    print(folder, flush=True)
    trace = Trace(folder)
    trace.record("Task", "started", task_id=folder.name, workflow="scheduler_unit_tests")
    trace.record("Plan", "selected", tools=["run_unit_test"], revision=REVISION)
    report = run_unit_test(args, folder, trace)
    trace.record("Report", "finished", **report)
    print(json.dumps(report))
    return 0 if report["status"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())

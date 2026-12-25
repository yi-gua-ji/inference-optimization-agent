"""Prepare and inspect a pinned Git checkout, with one trace per task."""
import argparse
import json
import subprocess
import time
from pathlib import Path
from uuid import uuid4

from ioa.agent_runtime import ROOT, Trace


def git(repo, *args, allowed=(0,)):
    result = subprocess.run(
        ["git", "--no-pager", "--literal-pathspecs", "-C", str(repo), *args],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        encoding="utf-8", errors="replace", timeout=45,
    )
    if result.returncode not in allowed:
        raise RuntimeError(result.stderr.strip() or f"git exited with code {result.returncode}")
    return result.stdout


def prepare_worktree(repo, revision, path, reuse=False):
    commit = git(repo, "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}").strip()
    if reuse:
        repo_common = git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir").strip()
        path_common = git(path, "rev-parse", "--path-format=absolute", "--git-common-dir").strip()
        top = git(path, "rev-parse", "--show-toplevel").strip()
        if Path(repo_common).resolve() != Path(path_common).resolve() or Path(top).resolve() != path:
            raise ValueError("Checkout must be a worktree of the selected repository")
    else:
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        git(repo, "-c", "core.autocrlf=false", "worktree", "add", "--detach", str(path), commit)
    head = git(path, "rev-parse", "HEAD").strip()
    if head != commit:
        raise ValueError(f"Expected {commit}, got {head}")
    return {"worktree": str(path), "commit": head}


def relative_source_path(value):
    path = Path(value)
    if not value or path.anchor or ".." in path.parts:
        raise ValueError("Use a path relative to the worktree")
    return path


def search_source(worktree, query, scope="."):
    if not query or len(query) > 256 or any(char in query for char in "\r\n\0"):
        raise ValueError("Use a nonempty, single-line literal query of at most 256 characters")
    scope = relative_source_path(scope).as_posix()
    try:
        output = git(worktree, "grep", "--null", "-n", "-I", "-F", "-m", "5", "-e", query,
                     "--", scope, allowed=(0, 1))
    except RuntimeError as exc:
        if "unknown switch" not in str(exc):
            raise
        # Older git releases (e.g. 2.34) lack grep --max-count.
        output = git(worktree, "grep", "--null", "-n", "-I", "-F", "-e", query,
                     "--", scope, allowed=(0, 1))
    hits = []
    for row in output.split("\n"):
        if not row:
            continue
        path, line, snippet = row.split("\0", 2)
        hits.append({"path": path, "line": int(line), "text": snippet[:500]})
    return {"matches": hits[:40], "truncated": len(hits) > 40}


def read_source(worktree, path, start, count):
    if start < 1 or not 1 <= count <= 120:
        raise ValueError("Line numbers start at 1 and reads are limited to 120 lines")
    relative = relative_source_path(path)
    candidate = worktree / relative
    if candidate.resolve(strict=True) != candidate:
        raise ValueError("Symlink reads are unsupported")
    git(worktree, "ls-files", "--error-unmatch", "--", relative.as_posix())
    if not candidate.is_file() or candidate.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("Expected a tracked text file of at most 2 MiB")
    lines = candidate.read_text(encoding="utf-8").splitlines()
    return {"path": relative.as_posix(), "lines": [
        {"line": number, "text": line[:1000]}
        for number, line in enumerate(lines[start - 1:start - 1 + count], start=start)
    ]}


def git_diff(worktree):
    patch = git(worktree, "diff", "--no-ext-diff", "--no-textconv", "--no-color", "HEAD", "--")
    status = git(worktree, "status", "--porcelain=v1", "--untracked-files=all").splitlines()
    return {"status": status[:100], "status_truncated": len(status) > 100,
            "diff": patch[:100_000], "diff_truncated": len(patch) > 100_000}


def record_tool(trace, name, state, fn, output_dir, **inputs):
    started = time.monotonic()
    trace.record(state, "tool_started", tool=name, inputs=inputs)
    try:
        result = fn()
        path = output_dir / f"{name}.json"
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        trace.record(state, "tool_finished", tool=name, status="failed", failure=str(exc),
                     duration_seconds=round(time.monotonic() - started, 3))
        raise
    trace.record(state, "tool_finished", tool=name, status="succeeded", result=path.name,
                 duration_seconds=round(time.monotonic() - started, 3))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--worktree", type=Path, required=True)
    parser.add_argument("--reuse-worktree", action="store_true")
    parser.add_argument("--query", required=True)
    parser.add_argument("--scope", default=".")
    parser.add_argument("--path")
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--count", type=int, default=25)
    parser.add_argument("--output", type=Path, default=ROOT / "agent-runs")
    args = parser.parse_args()
    repo = args.repo.expanduser().resolve()
    worktree = args.worktree.expanduser().resolve()
    folder = args.output.resolve() / uuid4().hex
    folder.mkdir(parents=True)
    print(folder, flush=True)
    trace = Trace(folder)
    trace.record("Task", "started", task_id=folder.name, workflow="source_inspection")
    checkout_tool = "verify_worktree" if args.reuse_worktree else "create_worktree"
    trace.record("Plan", "selected", tools=[checkout_tool, "search_source", "read_source", "git_diff"])
    try:
        checkout = record_tool(trace, checkout_tool, "Inspect",
                               lambda: prepare_worktree(repo, args.revision, worktree, args.reuse_worktree),
                               folder,
                               repo=str(repo), revision=args.revision, worktree=str(worktree))
        found = record_tool(trace, "search_source", "Inspect",
                            lambda: search_source(worktree, args.query, args.scope), folder,
                            query=args.query, scope=args.scope, commit=checkout["commit"])
        if args.path or found["matches"]:
            hit = found["matches"][0] if found["matches"] else None
            path = args.path or hit["path"]
            start = args.start if args.path else max(1, hit["line"] - 3)
            record_tool(trace, "read_source", "Inspect",
                        lambda: read_source(worktree, path, start, args.count), folder,
                        path=path, start=start, count=args.count)
        else:
            trace.record("Inspect", "tool_skipped", tool="read_source", reason="Search found no matches")
        diff = record_tool(trace, "git_diff", "Inspect", lambda: git_diff(worktree), folder,
                           commit=checkout["commit"])
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        trace.record("Report", "finished", status="failed", failure=str(exc))
        print(json.dumps({"status": "failed", "failure": str(exc)}))
        return 1
    report = {"status": "succeeded", **checkout, "matches": len(found["matches"]),
              "clean": not diff["status"]}
    trace.record("Report", "finished", **report)
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

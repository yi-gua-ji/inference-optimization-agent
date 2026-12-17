"""C3-05-01/02 smoke: dispatch run_microbenchmark through the real tool
registry on the server (same code path the SSH worker uses)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from agent.tool_registry import default_registry  # noqa: E402
from agent.trace import TaskTrace  # noqa: E402

task_dir = Path("agent-runs") / "smoke-c3-05" / "remote-smoke01"
task_dir.mkdir(parents=True, exist_ok=True)
trace = TaskTrace(task_dir)
result = default_registry().dispatch(
    "run_microbenchmark",
    {"preset": "smoke", "scenarios": ["S4"]},
    task_dir=task_dir, trace=trace, state="Remote")
print(json.dumps(result, indent=2)[:1200])

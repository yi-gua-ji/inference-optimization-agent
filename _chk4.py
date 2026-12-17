import json
from agent.budget import Budget
budget = Budget(max_microbenchmark_calls=2, max_microbenchmark_samples=200)
result = budget.reserve_tool("run_microbenchmark",
                             plan={"preset": "smoke"})
print("result:", result)
print("budget:", json.dumps(budget.to_dict()))

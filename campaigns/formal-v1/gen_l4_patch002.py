"""Generate the adapted L4 driver for D1 patch-002 on chunge."""
from pathlib import Path

ROOT = Path("/home/ycg/experiments/inference-optimization-agent")
SRC = ROOT / "acceptance-runs" / "c4-08-patch001-l4" / "l4_driver.py"
ACC = ROOT / "acceptance-runs" / "c4-08-patch002-l4"
ACC.mkdir(parents=True, exist_ok=True)
code = SRC.read_text(encoding="utf-8")
code = code.replace(
    'ACC = ROOT / "acceptance-runs" / "c4-08-patch001-l4"',
    'ACC = ROOT / "acceptance-runs" / "c4-08-patch002-l4"')
code = code.replace(
    'NOOP = ROOT / "candidate-workspaces" / "scheduler-patch-001" / "attempt-0002"',
    'NOOP = ROOT / "candidate-workspaces" / "scheduler-patch-002" / "attempt-0001"')
code = code.replace(
    'EXTRA_MODULES = "vllm.v1.core.kv_cache_coordinator"',
    'EXTRA_MODULES = "vllm.v1.core.kv_cache_manager,vllm.v1.core.sched.scheduler"')
code = code.replace(
    '"IOA_RUN_ID": "c4patch001-%s-p%02d-%s" % (load["id"], pair, variant),',
    '"IOA_RUN_ID": "c4patch002-%s-p%02d-%s" % (load["id"], pair, variant),')
code = code.replace(
    '    module_map = {"vllm.v1.core.kv_cache_coordinator":\n'
    '                  "vllm/v1/core/kv_cache_coordinator.py"}',
    '    module_map = {"vllm.v1.core.kv_cache_manager":\n'
    '                  "vllm/v1/core/kv_cache_manager.py",\n'
    '                  "vllm.v1.core.sched.scheduler":\n'
    '                  "vllm/v1/core/sched/scheduler.py"}')
(ACC / "l4_driver.py").write_text(code, encoding="utf-8")
print("GENERATED-PATCH002")

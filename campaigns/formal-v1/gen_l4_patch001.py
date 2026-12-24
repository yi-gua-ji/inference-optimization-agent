"""Generate the adapted L4 driver for C1 patch-001 on chunge."""
from pathlib import Path

ROOT = Path("/home/ycg/experiments/inference-optimization-agent")
SRC = ROOT / "campaigns" / "formal-v1" / "l4_driver.py"
ACC = ROOT / "acceptance-runs" / "c4-08-patch001-l4"
code = SRC.read_text(encoding="utf-8")
code = code.replace(
    'ACC = ROOT / "acceptance-runs" / "c4-07-noop-formal-v1"',
    'ACC = ROOT / "acceptance-runs" / "c4-08-patch001-l4"')
code = code.replace(
    'NOOP = ROOT / "candidate-workspaces" / "noop" / "attempt-0003"',
    'NOOP = ROOT / "candidate-workspaces" / "scheduler-patch-001" / "attempt-0002"')
code = code.replace(
    'NOOP_SRC = NOOP / "source"',
    'NOOP_SRC = NOOP / "source"\n'
    'EXTRA_MODULES = "vllm.v1.core.kv_cache_coordinator"')
code = code.replace(
    '"IOA_CANDIDATE_SOURCE": ident["source"],',
    '"IOA_CANDIDATE_SOURCE": ident["source"],\n'
    '        "IOA_EXTRA_MODULES": EXTRA_MODULES if variant == "ap" else "",')
code = code.replace(
    '"IOA_RUN_ID": "c4form-%s-p%02d-%s" % (load["id"], pair, variant),',
    '"IOA_RUN_ID": "c4patch001-%s-p%02d-%s" % (load["id"], pair, variant),')
code = code.replace(
    '    expected = ident["expected_scheduler_sha256"]\n'
    '    identity_ok = bool(rc == 0 and run_dir and not probe_errors\n'
    '                       and len(shas) == 1 and shas[0] == expected\n'
    '                       and engine_core)',
    '    expected = ident["expected_scheduler_sha256"]\n'
    '    extra_shas = {}\n'
    '    for p in probes:\n'
    '        for m, info in (p.get("extra_modules") or {}).items():\n'
    '            if info.get("sha256"):\n'
    '                extra_shas[m] = info["sha256"]\n'
    '    expected_extra = ident.get("expected_modified_files_sha256") or {}\n'
    '    module_map = {"vllm.v1.core.kv_cache_coordinator":\n'
    '                  "vllm/v1/core/kv_cache_coordinator.py"}\n'
    '    extra_expected = [m.strip() for m in EXTRA_MODULES.split(",")\n'
    '                      if m.strip()] if variant == "ap" else []\n'
    '    extra_ok = all(\n'
    '        extra_shas.get(m) == expected_extra.get(module_map.get(m, m))\n'
    '        for m in extra_expected)\n'
    '    identity_ok = bool(rc == 0 and run_dir and not probe_errors\n'
    '                       and len(shas) == 1 and shas[0] == expected\n'
    '                       and engine_core and extra_ok)')
code = code.replace(
    '        "loaded_scheduler_sha256s": shas,',
    '        "loaded_scheduler_sha256s": shas,\n'
    '        "loaded_extra_module_sha256s": extra_shas,\n'
    '        "expected_extra_module_sha256s": expected_extra,')
code = code.replace(
    '              "expected_scheduler_sha256": base_m.resulting_source_sha256},',
    '              "expected_scheduler_sha256": base_m.resulting_source_sha256,\n'
    '              "expected_modified_files_sha256": {}},')
code = code.replace(
    '              "expected_scheduler_sha256": noop_m.resulting_source_sha256},',
    '              "expected_scheduler_sha256": noop_m.resulting_source_sha256,\n'
    '              "expected_modified_files_sha256": noop_rec.get('
    '"modified_files_sha256") or {}},')
(ACC / "l4_driver.py").write_text(code, encoding="utf-8")
print("GENERATED")

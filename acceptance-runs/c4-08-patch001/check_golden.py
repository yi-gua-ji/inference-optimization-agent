import json
import sys

s = json.load(open("acceptance-runs/c4-08-patch001/l2/summary-c1-golden.json"))
print("batch:", s["batch_id"], "config_sha256:", s["config_sha256"][:16])
bad = 0
for k, v in sorted(s["correctness"].items()):
    n = len(v["invalid_sample_ids"])
    bad += n
    print(k, "reference:", v["reference_sha256"][:12], "invalid:", n)
print("GOLDEN-" + ("PASS" if bad == 0 and len(s["correctness"]) == 6
                  else "FAIL"))
sys.exit(0 if bad == 0 and len(s["correctness"]) == 6 else 1)

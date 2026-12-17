import json

report = json.load(open("acceptance-runs/c4-05a/verdict.json",
                        encoding="utf-8"))
print("verdict:", report["verdict"])
print("status:", json.dumps(report["status"]))
print("micro:", {s: v["improvement_pct"] for s, v in
                 report["evidence"]["microbenchmark"]["results"].items()})

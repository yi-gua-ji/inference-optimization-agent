import json
manifest = json.load(open("experiments/microbenchmark/golden/manifest.json",
                          encoding="utf-8"))
print("scenarios:", list(manifest["scenarios"]))
print("provenance:", sorted(manifest["provenance"]))

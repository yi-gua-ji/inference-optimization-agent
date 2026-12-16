import json
manifest = json.load(open("experiments/microbenchmark/golden/manifest.json",
                          encoding="utf-8"))
print("keys:", list(manifest["scenarios"]))

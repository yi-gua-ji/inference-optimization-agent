import json
base = ("experiments/microbenchmark/campaigns/c3-aa-preflight-v1/"
        "batches/batch-pair01-a/")
summary = json.load(open(base + "summary-pair01-a.json", encoding="utf-8"))
campaign = json.load(open("experiments/microbenchmark/campaigns/"
                          "c3-aa-preflight-v1/campaign.json",
                          encoding="utf-8"))
print("batch config_sha256:", summary.get("config_sha256"))
print("campaign config_sha256:", campaign.get("config_sha256"))
print("match:", summary.get("config_sha256") == campaign.get("config_sha256"))
print("invalid:", {k: v["invalid_sample_ids"]
                   for k, v in summary["correctness"].items()})

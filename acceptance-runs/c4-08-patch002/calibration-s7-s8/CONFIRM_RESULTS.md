# F-04.5 Part 3: S7-D/S8-M Confirmation Calibration Results

- campaign_id: `f04-5-confirm-s7d-s8m-20261224T094910Z-1943199`
- campaign_fingerprint_sha256: `79ce542c5a7f3bdd91b6d36189fa09f96c56b1b48b9e0e0983e0bbe1aafc52f3`
- generated_at: 2026-12-25T09:42:51+08:00
- experiment_class: **confirmation** (independent of historical exploratory runs; NOT merged)
- scope: pure CPU8 microbenchmark; no GPU, no `policy/calibration.json` edit, no D1 verdict

## 1. Completeness and Configuration Consistency

- arms verified: 80/80; raw samples: 40000/40000; invalid samples: 0; problems: 0
- runner config_sha256: `ea9b3b842d413df6a70a8abc9741156016c84d736c43659fe74cc275329cdb69, f03bdce4527c3470cf550db6add2396fa064860ca4254046324d8e035f465682`
- golden digests: `82b16f917d0a8e661468bd564345cbe3ac0d2e9fc4a208b28ee1d046658d8bbd, dd665042734849ea99d0e2def2bcd2fbb48332b610b6deee0c7dcd53df7991b2`
- AB/BA balance: aa/S7-D a_first=5 ap_first=5; aa/S8-M a_first=5 ap_first=5; ab/S7-D a_first=5 ap_first=5; ab/S8-M a_first=5 ap_first=5
- environment: {"cpu_affinity_counts": {"[8]": 80}, "governor_counts": {"powersave": 80}, "loadavg_first_arm": "1.91 4.66 4.06 1/4288 1943370", "loadavg_last_arm": "1.14 1.19 1.18 1/4167 2072835", "smt_sibling_nonidle_max": 25, "smt_sibling_nonidle_mean": 22.387, "smt_siblings_list": [8, 9]}

## 2. Paired Improvement Statistics (n=10 pairs per scenario)

| kind | scenario | median % | MAD % | positive % | bootstrap 95% CI % | t 95% CI % | max |swing| % |
|---|---|---:|---:|---:|---|---|---:|
| aa | S7-D | +0.758 | 0.603 | 80.0% (8/10) | [+0.118, +2.108] | [-0.499, +2.280] | 4.266 |
| aa | S8-M | +0.778 | 0.928 | 70.0% (7/10) | [-0.545, +1.627] | [-0.295, +1.692] | 3.175 |
| ab | S7-D | +7.812 | 0.793 | 100.0% (10/10) | [+6.803, +8.630] | [+6.806, +8.555] | 9.408 |
| ab | S8-M | +2.653 | 1.087 | 100.0% (10/10) | [+2.090, +4.168] | [+2.246, +3.847] | 4.600 |

Raw within-arm dispersion (median of per-arm MAD relative to median_ns): {"S7-D": {"arms": 40, "max_of_arm_mad_rel_pct": 1.859, "median_of_arm_mad_rel_pct": 1.566, "median_of_arm_p95_spread_rel_pct": 4.103}, "S8-M": {"arms": 40, "max_of_arm_mad_rel_pct": 1.57, "median_of_arm_mad_rel_pct": 1.294, "median_of_arm_p95_spread_rel_pct": 9.707}}

## 3. Exploratory Reference (comparison only, merged=false)

| scenario | A/A exploratory median % | A/A confirmation median % | A/B exploratory median % | A/B confirmation median % |
|---|---:|---:|---:|---:|
| S7-D | 0.126 | 0.758 | 7.999 | 7.812 |
| S8-M | 0.335 | 0.778 | 3.51 | 2.653 |

## 4. Noise Bandwidth Recommendation (`noise_bandwidth.json`)

Formula: `max(aa.max_abs_swing_pct, 3*aa.mad_pct, abs(aa.bootstrap_ci95_pct))`; A/B numbers are descriptive only.

| scenario | noise_band_pct | A/B median % | A/B bootstrap 95% CI % | A/B positive fraction |
|---|---:|---:|---|---:|
| S7-D | 4.266 | +7.812 | [+6.803, +8.630] | 100.0% |
| S8-M | 3.175 | +2.653 | [+2.090, +4.168] | 100.0% |

Global recommended noise_band_pct: 4.266

Full per-pair data: `confirm_summary.json`; environment probes: `env/` and per-batch `arm_env.json`.

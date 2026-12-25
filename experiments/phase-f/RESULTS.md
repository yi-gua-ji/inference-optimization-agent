# Phase F 冻结结果：真实 vLLM Scheduler 源码优化与统一验收

冻结日期：2026-12-25。所有实验、测试与判定均在 `ssh chunge` 的 RTX 4090 服务器 `~/experiments/inference-optimization-agent` 上实测；Windows 侧只用于文件编辑、同步与 git 提交。vLLM 基线提交 `01efc7ef781391e744ed08c3292817a773d654e6`（v0.10.2），被测模型 Qwen3-8B BF16。

## 1. 结论速览

| 候选 | 真实源码改动 | 最终引擎判定 | 判定原因 | 处置 |
|---|---|---|---|---|
| noop（无语义变化） | 无 | `INCONCLUSIVE` | `NO_E2E_GAIN`（best hard delta −0.086%） | 保留基线 |
| C1 `scheduler-patch-001` | `vllm/v1/core/kv_cache_coordinator.py` 单 group 快速路径 | `INCONCLUSIVE` | `STALE_OR_INVALID_EVIDENCE`（L3 baseline 臂停顿污染） | 保留基线，L3 需重采 |
| D1 `scheduler-patch-002`（原始复评，6bd0bb4） | `kv_cache_manager.py` + `sched/scheduler.py` 增量缓存块 ID | `INCONCLUSIVE` | `NO_E2E_GAIN`（best hard delta −0.207%） | 保留基线 |
| **D1 版本化复评（冻结策略 v2）** | 同上，24 臂 GPU 原始数据不变 | **`PERFORMANCE_TRADEOFF`** | **`SOFT_REGRESSION`**（E2 `output_throughput` −1.133% < −1.0% 软容差，同时 S7-D 微基准有已校准局部胜利） | `DO_NOT_MERGE_KEEP_BASELINE` |

统一引擎 `evaluation.acceptance_engine.judge_with_reason()` 的完整消费链：`candidate_identity`、`build`、`unit_tests`、`correctness`、`microbenchmark`、`e2e`；`missing_evidence=[]`、`skipped_stages=[]`。`rollback_action` 是策略动作，明确标注 `is_engine_judgment=false`，与优化判定分离。

按冻结策略，D1 **不是**可接受的端到端性能优化：4 负载中最好的硬指标改善仅 −0.207%（远低于 `min_e2e_gain_pct=5.0%`），E2 吞吐存在 −1.133% 的真实软退化（在 5% 硬回归阈值内），但 S7-D 局部调度延迟有 +5.925%（3 对）/+7.812%（10 对）的确认收益。版本化报告与策略差异见 [POLICY_VERSION_DIFF.md](../../acceptance-runs/c4-08-patch002-l4/v2-frozen-20261224/POLICY_VERSION_DIFF.md)。

## 2. 真实源码 Patch 与身份绑定

- C1：`acceptance-runs/c4-08-patch001/c1-coordinator-fastpath.diff`，用 MRO 检查保留 `CrossAttentionManager` 子类语义；L4 最佳吞吐 +0.523%，局部理论上限 <2%。
- D1：`acceptance-runs/c4-08-patch002/d1-block-ids.diff`，`patch_sha256=2f381a06b23c793f3acf57ecf522aef5c60122d6529c960f05d3bf6819eb19b8`；候选 `scheduler-patch-002/attempt-0001`，`resulting_source_sha256=f3feed25...`。
- 候选源码通过 `candidate-workspaces/` 隔离；L1/L2/L3/L4 均绑定实际 worktree 与文件 SHA-256。L4 24/24 臂 `identity_ok=true`，serving wrapper 通过 `IOA_CANDIDATE_SOURCE` + `sitecustomize.py` + `IOA_EXTRA_MODULES` 证明真实 EngineCore 进程加载的 `scheduler.py` / `kv_cache_manager.py` 路径与 SHA-256；早期 24 臂未绑定身份的实验降级为 `EXPLORATORY_NOT_IDENTITY_BOUND`，历史记录保留。

## 3. 四级验收证据（D1 版本化复评）

- **L1**：真实候选源码上游 46 项调度器测试 + 针对性回归测试通过；构建身份探针与 manifest 一致。
- **L2**：8 场景 × 100 样本 Golden 校验全通过（0 invalid）；100 条模型输出与 Ref1/Ref2/Ref3 严格比较全通过（0 token mismatch，max matched logprob delta 0.0）。禁止手写 `model_output_passed=True`。
- **L3**：`ab-patch002-v2`，3 对 AB/BA、CPU8 单核串行、`off_timed`、`formal` preset、500 样本/50 warmup、8 场景；`validate_l3_metadata()` 12/12 检查通过（从真实 `config.json` 与 batch `summary-*.json` 读取，不解析 shell 文本）。逐配对改善率中位数：S1 −0.519%、S2 +0.657%、S3 +1.361%、S4 +1.180%、S5 +0.970%、S6 +0.151%、S7-D +5.925%、S8-M +2.422%。
- **L4**：4 负载 × 3 独立配对 × 2 臂 = 24 臂，24/24 身份通过，11 项原始指标完整有限非 bool。主判定口径为每负载 3 个**逐配对改善率中位数**（先按指标方向应用符号），`baseline_medians`/`candidate_medians` 原始值保留供独立复算；每负载 workload SHA、源码身份、配对唯一性由 `validate_l4_pairs` 严格校验。

## 4. S7-D / S8-M 正式确认校准

确认实验 `f04-5-confirm-s7d-s8m-20261224T094910Z-1943199` 与历史探索性数据完全隔离（`exploratory_data_merged=false`）：80 臂、40000 原始样本、0 invalid、AB/BA 4 个单元均 5:5 平衡、CPU8 `[8]` 80/80、逐臂 Golden digest 与 config_sha256 严格校验通过（`completeness.ok=true`）。

| 场景 | A/A 中位 % | A/A MAD % | A/A 最大摆幅 % | A/B 中位 % | A/B bootstrap 95% CI % | 正收益占比 | 注册噪声带 % |
|---|---:|---:|---:|---:|---|---:|---:|
| S7-D | +0.758 | 0.603 | 4.266 | +7.812 | [+6.803, +8.630] | 10/10 | 4.266 |
| S8-M | +0.778 | 0.928 | 3.175 | +2.653 | [+2.090, +4.168] | 10/10 | 3.175 |

噪声带公式 `max(aa.max_abs_swing_pct, 3*aa.mad_pct, abs(aa.bootstrap_ci95_pct))`，由独立 A/A 数据推导，未引用任何 D1 verdict。已注册进 `experiments/microbenchmark/calibration.json` 与 `evaluation/acceptance_policy_v2.json`；冻结的软容差 `output_throughput 1.0%`、`p50_tpot_ms 1.0%` 与硬阈值 5.0% 均未改动。

## 5. 防污染、反例测试与复现

- 早期 noop L3 S1 +55.57% 由 D1–D4 pilot 证明是 baseline 臂停顿污染（D1 −2.438%、D2 +1.72%、D3 −1.36%、D4 −0.92%），原始 campaign 标 `INVALID_FOR_ACCEPTANCE` 保留；C1 同类污染显式降级 `micro.execution_status=invalid`、`recollect_required=true`。
- 串行注入校准（spin 0/7/37/111µs，S4，10 对 AB/BA）：−1.406% / −1.524% / −5.483% / −16.233%，后两档正确判回归。
- 服务器全量单元测试：`python3 -m unittest discover -q` → `Ran 276 tests, OK (skipped=3)`；包含 P0-4.1 9 项、F-02.5 6 项、F-04.5 9 项、S7/S8 注册 4 项反例测试。
- 归档：`archives/records-2026-12-25-phase-f.zip`（SHA-256 见同名 `.sha256`）；`acceptance-runs/c4-08-patch002/SHA256SUMS`、`acceptance-runs/c4-08-patch002-l4/SHA256SUMS`、`acceptance-runs/c4-08-patch002/calibration-s7-s8/SHA256SUMS`。
- 版本化复评复现命令（在 chunge 实验目录）：

```bash
source .venv/bin/activate
python3 campaigns/formal-v1/build_d1_verdict.py \
  --out-dir acceptance-runs/c4-08-patch002-l4/v2-frozen-20261224 \
  --l3-campaign acceptance-runs/c4-08-patch002/ab-patch002-v2 \
  --l3-summary acceptance-runs/c4-08-patch002/ab_summary_v2.json \
  --aa-noise acceptance-runs/c4-08-patch002/aa_noise_v2.json
```

## 6. 未解决问题与边界

- 两个真实 Patch 均未达到 ≥5% 的端到端收益，D1 仅获局部微基准确认收益并伴随 E2 吞吐软退化，因此 Phase F 的结论是**完成可复现的真实源码修改与严格验收闭环，未产生可接受的性能优化**。
- Profiling V2 的 cProfile 使 `schedule()` cumtime 膨胀 2.56×/2.66×/3.51×，仅用于热点排序，不用于正式性能测量；mixed 场景 27.5% 曾被识别为停顿归因失真。
- Phase D 四个 Agent Skills 尚未实现；Phase E 经验检索有无对照实验尚未开展；不寻找第三个 Patch，不扩建无关基础设施。

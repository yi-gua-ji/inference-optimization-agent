# Inference Optimization Agent 技术报告

冻结交付日期：2026-12-28。所有实验、判定与验证读取均在 `ssh chunge` 的 `~/experiments/inference-optimization-agent` 上完成；Windows 侧仅用于文档编辑、同步与由负责人执行的 git commit。本报告未调用任何真实 API，所有数字均来自已归档真实产物。

## 1. 问题陈述

面向真实推理引擎的自动化研发 Agent 面临两类极易被掩盖的错误：一是**性能结论不可信**（并行计时污染、baseline 臂停顿、cProfile 探针膨胀、臂与源码身份错绑，导致“假提速”）；二是**Agent 评测结论不可信**（条件未生效却声称做了对照、重复样本当独立样本、开发集当保留集、费用未知却虚构金额）。

项目以 vLLM 为目标引擎，围绕一个核心问题构建闭环：**给定真实源码修改候选，如何证明改动确实加载了正确源码、没有破坏正确性、在受控噪声下产生了可复现的收益，或者如实判定未达标？** 以及：**经验库（Memory）与可执行 Skills 是否真的提高 Agent 在固定任务集上的表现？**

实验基座：RTX 4090，vLLM 0.10.2 pinned commit `01efc7ef781391e744ed08c3292817a773d654e6`，被测模型 Qwen3-8B BF16；Agent 决策模型在正式评测中为 `deepseek-flash`（请求与返回模型均记录为该值）。

## 2. 系统架构

### 2.1 研发闭环与工具层

13 状态任务状态机 `Task → Plan → Inspect → Baseline → Profile → Hypothesis → Modify → Test → Correctness → Benchmark → Evaluate → Memory → Report`（`agent/state_machine.py`、`agent/safety_guard.py`、`agent/orchestrator.py`）；Tool Registry 统一注册并执行 11 个工具（`agent/tool_registry.py`），所有调用以 `tool_started`/`tool_finished`/`decision` 写入统一 `trace.jsonl`。代码修改限定在隔离 `candidate-workspaces/` 与容器/Git Worktree，SQLite + JSONL 保存经验、任务与轨迹。经验库 12 条种子经验由真实实验导入，历史观察统一标 `observed`。

### 2.2 L1–L4 四级验收与统一判定

`evaluation/acceptance_engine.judge_with_reason()` 完整消费 `candidate_identity`、`build`、`unit_tests`、`correctness`、`microbenchmark`、`e2e`，输出 `missing_evidence=[]`、`skipped_stages=[]` 与结构化 `reason_code`；`rollback_action` 是策略操作（`is_engine_judgment=false`），与引擎判定显式分离。

- **L1**：真实候选源码上游 46 项调度器测试 + 针对性回归测试（D1 6/6 OK），构建身份探针与 manifest 一致。
- **L2**：8 场景 × 100 样本 Golden 校验（0 invalid）；100 条模型输出与 Ref1/Ref2/Ref3 严格比较（0 token mismatch，max matched logprob delta 0.0），禁止手写 `model_output_passed=True`。
- **L3**：`formal` preset、CPU8 单核串行、`off_timed`、500 样本/50 warmup、AB/BA 配对；`validate_l3_metadata()` 12/12 从真实 `config.json` 与 batch `summary-*.json` 读取校验，不解析 shell 文本。
- **L4**：4 负载（E1 128×1、E2 128×2、E3 512×1、E4 512×2）× 3 独立配对 × 2 臂 = 24 臂；11 项原始指标完整有限非 bool；`validate_l4_pairs` 校验负载指纹、源码身份与配对唯一性。

### 2.3 源码身份绑定

每个候选绑定 `candidate_id`、`attempt`、`patch_sha256`、`resulting_source_sha256` 与隔离 worktree 路径。D1 `scheduler-patch-002/attempt-0001` 的 `patch_sha256=2f381a06b23c793f3acf57ecf522aef5c60122d6529c960f05d3bf6819eb19b8`；L4 24/24 臂 `identity_ok=true`，serving wrapper 通过 `IOA_CANDIDATE_SOURCE` + `sitecustomize.py` + `IOA_EXTRA_MODULES` 证明真实 EngineCore 进程加载的 `scheduler.py`（`f3feed259ae0…`）与 `kv_cache_manager.py`（`dad00792482b…`）路径和 SHA-256。早期 24 臂未绑定身份的实验降级为 `EXPLORATORY_NOT_IDENTITY_BOUND`，历史记录保留。

### 2.4 Profiling V2

`microbench/profile_v2.py` 在 Fresh Prefill / Decode / Mixed 三场景每次重建 Scheduler，9 进程全部 `exit=0`，输出 `stats.csv`/`validation.json`/`summary.json`。cProfile 使 `schedule()` cumtime 膨胀 **2.56× / 2.66× / 3.51×**，因此只用于热点排序，不用于正式性能测量；mixed 场景曾有 27.5% 被识别为停顿归因失真（`skills/gpu_profiling_analysis/SKILL.md` 以实测每调用率与阈值检测，不硬编码结论，`measured_speedup_pct` 恒为 `null`）。正式 GPU 侧由 Nsight Systems CUDA 跟踪 + SQLite 导出支撑（`profile_report.summarize_profile()`）。

### 2.5 四个可执行 Skills

Phase D 落地四个 Skills（`skills/`）：`Benchmark Result Interpretation`、`Correctness Regression`、`GPU Profiling Analysis`、`Inference Bottleneck Diagnosis`。每个含 `SKILL.md`、独立 CLI `run_skill.py`、`schema.json` 与由真实归档产物生成的 `example.json`/`example_output.json`，输出结构化 JSON 而非自然语言建议；调用真实 `ioa/compare.py`、`ioa/performance_comparison.py`、`ioa/correctness.py`、`ioa/correctness_faults.py`、`profile_report.py`。专项测试 28 项、chunge 全量 `python3 -m unittest discover -q` 304→369 项通过（随阶段增长）。注意 `skills/README.md` 仍保留部分“Planned”表格，完成状态以 `项目书.md` Phase D 与四个实际目录为准。

### 2.6 2×2 因子评测 Harness

Phase G-01 修复 C-6/Phase E v4 的两项 P0 有效性 bug（Memory ON 自动检索跳过 15/15；Memory OFF 基线 6 题仍读取经验库，v4 因此降级为开发实验、不作正式 A/B 结论）后，形成 `base / memory_only / skills_only / full` 四臂 2×2 设计。冻结 `experiments/agent/campaign_manifest.json` 与逐文件 `source_manifest.json`（G-01.6 版 174 个执行相关文件，`source_manifest_sha256=1c82e36fa19b8dcd4cbcd1a82a4251f3fad7e938ca4b42d9990514215b4bd2dc`），正式模式引入 `execution_mode=mock|real` 身份隔离；`INVALID_EXPERIMENT` 条件审计器、只读经验快照、Skills 注入证明、不可变 `attempt_ledger.json`（预算累计含失败重试并从账本重建）、60 s 心跳与 `COMPLETED` 严格门禁。G-01.5 180 次 Mock + G-01.6 180 次 Mock 与 4 项故障模拟（中断恢复、失败重试累计、Real 误用 Mock 目录拒绝、源码漂移拒绝）全部通过；chunge 全量 `Ran 369 tests, OK (skipped=3)`。

## 3. 真实源码 Patch 与诚实结果

| 候选 | 真实改动 | 引擎判定 | 处置 |
|---|---|---|---|
| noop | 无语义变化 | `INCONCLUSIVE / NO_E2E_GAIN`（best hard delta −0.086%） | 保留基线 |
| C1 `scheduler-patch-001` | `vllm/v1/core/kv_cache_coordinator.py` 单 group 快速路径（MRO 检查保留 `CrossAttentionManager` 子类语义） | `INCONCLUSIVE / STALE_OR_INVALID_EVIDENCE`（L3 baseline 臂停顿污染） | 保留基线，L3 需重采 |
| D1 `scheduler-patch-002` 原始复评 | `kv_cache_manager.py` + `sched/scheduler.py` 增量缓存块 ID | `INCONCLUSIVE / NO_E2E_GAIN`（best hard delta −0.207%） | 保留基线 |
| **D1 版本化复评** | 同上，24 臂 GPU 原始数据不变 | **`PERFORMANCE_TRADEOFF / SOFT_REGRESSION`** | **`DO_NOT_MERGE_KEEP_BASELINE`** |

C1 最佳 L4 吞吐 +0.523%，局部理论上限 <2%；其 L3 `micro.execution_status=invalid`、`recollect_required=true`。污染诊断依据 D1–D4 pilot（baseline 臂停顿：−2.438% / +1.72% / −1.36% / −0.92%），早期 noop L3 S1 +55.57% 原始 campaign 标 `INVALID_FOR_ACCEPTANCE` 保留。

D1 版本化复评（`acceptance-runs/c4-08-patch002-l4/v2-frozen-20261224/verdict.json`）：

- **L3 逐配对改善率中位数**：S1 −0.519%、S2 +0.657%、S3 +1.361%、S4 +1.180%、S5 +0.970%、S6 +0.151%、**S7-D +5.925%**、**S8-M +2.422%**；12/12 元数据校验通过，`baseline_arm_stall_confirmed=false`。
- **S7-D/S8-M 确认校准**（`f04-5-confirm-s7d-s8m-20261224T094910Z-1943199`，80 臂、40000 样本、0 invalid、AB/BA 4 单元均 5:5 平衡，`exploratory_data_merged=false`）：A/A 中位 +0.758% / +0.778%，A/A MAD 0.603% / 0.928%，注册噪声带 4.266% / 3.175%；A/B 中位 +7.812%（bootstrap 95% CI [+6.803, +8.630]）/ +2.653%（[+2.090, +4.168]），正收益占比均 10/10。
- **补充收益规则**：`median > noise_band_pct` 且 `positive_pair_fraction >= 0.8` 才算 `win`。故 S7-D `+5.925% > 4.266%` 判 `win`；S8-M `+2.422% <= 3.175%` 明确判 `within_noise_band`（不作收益声称）。
- **L4 主判定**：4 负载最好的硬指标改善仅 −0.207%（远低于 `min_e2e_gain_pct=5.0%`）；E2 `output_throughput` −1.133% 落在软退化带（超过 −1.0% 软容差、未到 −5.0% 硬回归），E2 `p50_tpot_ms` −0.856% 在软容差内；`reason_detail` 为 `Soft regressions ['output_throughput'] without sufficient hard gain; soft_noise_within_tolerance=['p50_tpot_ms']`。

D1 L4 逐配对中位数主指标 `output_throughput`（带符号改善 %，正=候选更优）：

| 负载 | E1 (128×1) | E2 (128×2) | E3 (512×1) | E4 (512×2) |
|---|---:|---:|---:|---:|
| `output_throughput`（带符号改善 %） | +0.026 | **−1.133** | −0.031 | +0.060 |
| 判定关注点 | 噪声内 | `SOFT_REGRESSION` | 噪声内 | 噪声内 |

注：`p50_tpot_ms` 等其余 10 项指标的逐负载逐配对值完整保存在 `verdict.json` 的 `l4.per_load.*.all_metrics_signed_improvement_pct` 与 `per_pair_signed_improvement_pct`（E2 `p50_tpot_ms` 为 −0.856%，落在 −1.0% 软容差内），可供独立复算。E4 单对 `p50_ttft_ms` 出现 +18.086% / −20.53% 的配对级抖动，正是采用逐配对中位数而非单对极值的原因。

结论：**完成了两个真实源码修改与严格验收闭环，未产生可接受的性能优化。**

## 4. 统计方法论

1. **逐配对中位数主口径**：每负载按指标方向先计算 3 个独立配对的带符号改善率（`higher_better=(ap-a)/a*100`，`lower_better=(a-ap)/a*100`，正号=候选更优），取中位数；`baseline_medians`/`candidate_medians` 原始臂中位数保留供独立复算，不参与比率判定。
2. **A/A 噪声带**：微基准正式 10 对 AB/BA × 6 场景，改善 MAD 0.475–0.925%、max swing 1.503–4.382%，注册阈值 S1 5.0 / S2 3.0 / S3 3.5 / S4 3.5 / S5 3.0 / S6 2.0%；周末 E2E 40 对 A/A（4 负载 × 10 对）`output_throughput` MAD 0.064–0.126%、`p99_tpot_ms` MAD 0.052–0.296%（l1 batch2 时钟停顿异常对 −16.726%/+32.426% 保留，MAD 稳健）。S7-D/S8-M 噪声带公式 `max(aa.max_abs_swing_pct, 3*aa.mad_pct, abs(aa.bootstrap_ci95_pct))`，仅由独立确认 A/A 推导。
3. **冻结软容差**：`evaluation/acceptance_policy_v2.json` 的 `policy_version=v2-frozen-20261224`、`frozen_utc=2026-12-24`，软容差 `output_throughput 1.0%`、`p50_tpot_ms 1.0%` 来自周末 A/A MAD（约 8× 最坏吞吐 MAD；TPOT 取 3×0.296%=0.888% 上取整），硬回归与最小收益阈值均保持 5.0%。`freeze_statement` 与 `POLICY_VERSION_DIFF.md` 明确声明冻结先于 D1 正式复评、未引用任何候选 verdict，三带划分：正常噪声 / 软退化 / 硬回归。
4. **串行注入校准**（`experiments/microbenchmark/c4-07-serial-calibration.json`，S4、10 对 AB/BA，容差 3.5%）：

| 变体 | 注入 spin | 实测中位改善 | 预期 | 判定 |
|---|---:|---:|---:|---|
| C0 | 0 µs | −1.406% | ~0（wrapper 开销） | `WITHIN_TOLERANCE` |
| C1 | 7 µs | −1.524% | ~−1% | `WITHIN_TOLERANCE` |
| C2 | 37 µs | −5.483% | ~−5% | `REGRESSION` |
| C3 | 111 µs | −16.233% | ~−15% | `REGRESSION` |

证明正式链路能捕获已知量级的真实退化而非只认收益；并行旧数据标 `INVALID_FOR_ACCEPTANCE`，不与正式串行数据混用。

5. **S7-D/S8-M 确认校准详情**（`acceptance-runs/c4-08-patch002/calibration-s7-s8/noise_bandwidth.json`）：

| 场景 | A/A 中位 | A/A MAD | 注册噪声带 | A/B 中位 | A/B bootstrap 95% CI | A/B 正收益 |
|---|---:|---:|---:|---:|---|---:|
| S7-D | +0.758% | 0.603% | 4.266% | +7.812% | [+6.803, +8.630] | 10/10 |
| S8-M | +0.778% | 0.928% | 3.175% | +2.653% | [+2.090, +4.168] | 10/10 |

6. **描述性不确定性与 2×2**：G-02 以 `task_id` 为聚类单元做 paired bootstrap（15 clusters、4000 次、seed 42），同一任务的所有重复与配对臂一起重采样；因子分解按四臂 `raw_score` 均值计算主效应与交互。两者均为描述性，不作显著性或因果宣称。

## 5. Phase G-02 正式评测结果

`agent-runs/g02-real/G02_RESULTS.json`：`campaign_version=g02-frozen-20261225-v3-real`，15 任务 × 4 臂 × 3 重复 = 180 次，45 个四臂配对块固定种子平衡打乱；`COMPLETED`、`completion_gate.valid=true`、`violations=[]`、180/180 有效、0 `INVALID_EXPERIMENT`、0 重复/缺失/额外格、0 Mock 混入；尝试账本 181 条（含 1 次失败重试现场独立保留）。

| 臂 | 通过率 | raw_score 均值 | Pass@3 / Pass³ | dev / 声明 held_out | veto |
|---|---:|---:|---:|---:|---:|
| base | 22/45 = 48.89% | 85.38 | 0.667 / 0.333 | 46.67% / 53.33% | 12 |
| memory_only | 34/45 = 75.56% | 91.13 | 0.800 / 0.667 | 76.67% / 73.33% | 11 |
| skills_only | 27/45 = 60.00% | 86.40 | 0.667 / 0.467 | 53.33% / 73.33% | 10 |
| full | 34/45 = 75.56% | 91.84 | 0.800 / 0.667 | 76.67% / 73.33% | 10 |

配对 vs base（45 格）：`raw_score` Δ 均值 +5.76（净得 16/净失 4，聚类 CI95 [−1.80, +12.53]）、+1.02（10/5，[−5.47, +6.71]）、+6.47（15/3，[+0.98, +12.04]）。2×2 因子：Memory 主效应 **+5.595**、Skills 主效应 **+0.865**、Memory×Skills 交互 **−0.31**。

七类分类指标（按臂，%）：

| 臂 | Tool Execution | Task Success | Evidence Grounding | Numerical Accuracy | Format Compliance | Verdict Accuracy | Recovery Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 26.67 | 48.89 | 66.67 | 50.00 | 97.78 | 82.22 | 44.44 |
| memory_only | 64.44 | 75.56 | 84.44 | 50.00 | 93.33 | 86.67 | 100.00 |
| skills_only | 51.11 | 60.00 | 82.22 | 50.00 | 95.56 | 77.78 | 100.00 |
| full | 62.22 | 75.56 | 84.44 | 50.00 | 95.56 | 91.11 | 100.00 |

资源（含失败重试，全 181 次尝试）：8,674,867 输入 + 1,693,219 输出 token，1,629 次 LLM 调用、1,232 次工具调用、11,371.38 s（≈3.16 h）墙钟；`actual_cost_usd=null`、`gpu_benchmark_calls=null`、费用未知不虚构（预算上限 18M 输入 / 4M 输出 / 16 h，均无违规）。

**边界**：15 题均经历多轮开发调试（10 dev + 5 声明 held_out，非真正未触碰保留集），聚类 bootstrap 区间仅为描述性不确定性，不作统计显著性或因果宣称。

## 6. 局限与后续工作

- 两个真实 Patch 均无 ≥5% 端到端收益，D1 不合并；C1 的 L3 污染证据需重采后才能重新判定，但当前不寻找第三个 Patch。
- G-03：另建**真正未参与调试**的保留集，先冻结任务与 oracle，再在独立任务上重复 2×2，以检验经验迁移与泛化。
- 补齐“经验迁移实验”、完整 Docker 部署说明与可复现 Demo（`项目书.md` 中仍未勾选项）；若将来配置价格表，需显式重新冻结 manifest 后再报告费用。
- cProfile 仅热点排序；正式性能结论必须来自 A/A 校准后的配对 L3/L4 与真实源码身份绑定。

## 7. 复现命令（在 chunge 实验目录，`source .venv/bin/activate`）

```bash
# 全量单元测试（369 项，skipped=3）
python3 -m unittest discover -q

# D1 版本化 verdict 重算（24 臂 GPU 原始数据不变）
python3 campaigns/formal-v1/build_d1_verdict.py \
  --out-dir acceptance-runs/c4-08-patch002-l4/v2-frozen-20261224 \
  --l3-campaign acceptance-runs/c4-08-patch002/ab-patch002-v2 \
  --l3-summary acceptance-runs/c4-08-patch002/ab_summary_v2.json \
  --aa-noise acceptance-runs/c4-08-patch002/aa_noise_v2.json

# Skills 自检与故障注入检查
python3 skills/benchmark_result_interpretation/run_skill.py --self-test
python3 skills/correctness_regression/run_skill.py --input skills/correctness_regression/example.json --fault-injection-check
python3 skills/gpu_profiling_analysis/run_skill.py --input skills/gpu_profiling_analysis/example.json
python3 skills/inference_bottleneck_diagnosis/run_skill.py --input skills/inference_bottleneck_diagnosis/example.json

# G-02 只读状态检查（无 API / 无 GPU / 无写入）
python3 experiments/agent/run_g02.py --execute-real-180 --status-only

# 原始 verdict 与版本化 verdict 对比（原始文件不可覆盖）
python3 -m json.tool acceptance-runs/c4-08-patch002-l4/verdict.json | head -30
python3 -m json.tool acceptance-runs/c4-08-patch002-l4/v2-frozen-20261224/verdict.json | head -30
```

## 8. 产物索引

| 主题 | 路径 |
|---|---|
| Phase F 冻结结论 | `experiments/phase-f/RESULTS.md` |
| D1 版本化 verdict / 策略差异 | `acceptance-runs/c4-08-patch002-l4/v2-frozen-20261224/{verdict.json,POLICY_VERSION_DIFF.md,REPORT.md}` |
| 冻结策略与 A/A 依据 | `evaluation/acceptance_policy_v2.json`、`experiments/microbenchmark/calibration.json` |
| 串行注入校准 | `experiments/microbenchmark/c4-07-serial-calibration.json` |
| S7-D/S8-M 噪声带 | `acceptance-runs/c4-08-patch002/calibration-s7-s8/{noise_bandwidth.json,confirm_summary.json}` |
| C1 / D1 源码 Diff | `acceptance-runs/c4-08-patch001/c1-coordinator-fastpath.diff`、`acceptance-runs/c4-08-patch002/d1-block-ids.diff` |
| Skills 与专项测试 | `skills/README.md`、`skills/*/run_skill.py`、`skills/test_skills_{a,b}.py` |
| Phase G 报告 | `experiments/agent/{PHASE_G_PILOT_REPORT.md,PHASE_G015_MOCK_REHEARSAL.md,PHASE_G016_REPORT.md,PHASE_G02_RESULTS.md}` |
| G-02 正式原始结果 | `agent-runs/g02-real/{G02_RESULTS.json,G02_RESULTS.md,state.json,attempt_ledger.json,events.jsonl,task_order.json}` |
| 冻结 manifest | `experiments/agent/campaign_manifest.json`、`source_manifest.json`（见 G-01.6 报告） |
| 归档与校验 | `archives/records-2026-12-25-{phase-f,phase-g01,phase-g015,phase-g016}.zip` 及同名 `.sha256`；`acceptance-runs/c4-08-patch002{,-l4}/SHA256SUMS` |

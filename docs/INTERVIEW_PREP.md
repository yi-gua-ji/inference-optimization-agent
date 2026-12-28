# 面试问答与项目串讲准备（Inference Optimization Agent）

统一口径：所有数字来自 `ssh chunge` 上 `~/experiments/inference-optimization-agent` 的归档产物，索引见 `docs/TECHNICAL_REPORT.md`。不宣称性能优化成功、统计显著、因果有效或虚构 API 费用。

## 1. 用一分钟介绍这个项目，它的核心难点是什么？

项目是面向真实 vLLM 推理引擎的自动化研发 Agent，同时包含一套可审计的 Agent 能力评测。核心不是“让 LLM 改代码”，而是把**源码身份、正确性、受控噪声、实验条件有效性**做成机器可判定的闭环。两个难点：① 性能结论易被并行计时、baseline 臂停顿、cProfile 探针膨胀、源码错绑污染；② Agent 对照实验易出现“条件没生效却声称做了对照”和“开发集当保留集”。对应的解法是 L1–L4 四级验收 + 冻结策略 + 2×2 条件审计，证据见 `experiments/phase-f/RESULTS.md`、`experiments/agent/PHASE_G_PILOT_REPORT.md`、`agent-runs/g02-real/G02_RESULTS.json`。

## 2. 为什么 D1 没有合并？它的局部收益不算成功吗？

D1（`scheduler-patch-002`，`acceptance-runs/c4-08-patch002/d1-block-ids.diff`，`patch_sha256=2f381a06…`）增量缓存块 ID 在 L3 确实有局部确认收益：S7-D 逐配对中位数 +5.925% > 4.266% 注册噪声带、3/3 正对，判 `win`；但 S8-M +2.422% ≤ 3.175% 判 `within_noise_band`。L4 24 臂中最好的硬指标改善只有 −0.207%，远低于 `min_e2e_gain_pct=5.0%`，且 E2 `output_throughput` 为 −1.133%，落在 −1.0% 软容差与 −5.0% 硬回归之间，构成真实软退化。因此 `evaluation.acceptance_engine.judge_with_reason()` 输出 `PERFORMANCE_TRADEOFF / SOFT_REGRESSION`，策略动作 `DO_NOT_MERGE_KEEP_BASELINE`（`acceptance-runs/c4-08-patch002-l4/v2-frozen-20261224/verdict.json`、`POLICY_VERSION_DIFF.md`）。局部微基准确认收益不能替代端到端收益，这就是不合并的原因。

## 3. A/A 噪声带与 1.0% 软容差是如何冻结的？怎么证明没有按 D1 verdict 反向调参？

全部阈值只由独立 A/A 数据推导，且先于 D1 正式版本化复评：`evaluation/acceptance_policy_v2.json` 的 `policy_version=v2-frozen-20261224`、`frozen_utc=2026-12-24` 明确写有 `freeze_statement`（不引用任何候选 verdict）。来源三处：① 微基准 10 对 AB/BA × S1–S6，MAD 0.475–0.925%、max swing 1.503–4.382%，注册阈值 S1 5.0% 至 S6 2.0%；② 周末 40 对 E2E A/A（`weekend/aa_weekend_summary.json`），`output_throughput` MAD 0.064–0.126%（1.0% ≈ 8× 最坏 MAD），`p99_tpot_ms` MAD 0.052–0.296%（3×0.296%=0.888% 上取整到 1.0%）；③ S7-D/S8-M 独立确认 A/A（10 对/场景，80 臂、40000 样本、0 invalid，`exploratory_data_merged=false`），按 `max(aa.max_abs_swing_pct, 3*aa.mad_pct, abs(aa.bootstrap_ci95_pct))` 得 4.266% / 3.175%（`acceptance-runs/c4-08-patch002/calibration-s7-s8/noise_bandwidth.json`）。原始 5 对探索性 A/A 保留为 `exploratory_reference_only`，不合并。`POLICY_VERSION_DIFF.md` 逐项列出“改了什么/没改什么”：硬回归 5.0%、`min_e2e_gain_pct=5.0%`、软容差 1.0% 均未改动，24 臂原始数据不变。

## 4. C1 的 L3 污染是怎么诊断出来的？

C1（`c1-coordinator-fastpath.diff`）L4 最佳吞吐 +0.523%，但 L3 出现极端 S1 +55.57% 类读数。用 D1–D4 pilot 做 baseline 臂停顿定位，得到 −2.438% / +1.72% / −1.36% / −0.92%，说明是 baseline 臂被停顿污染而非候选变快；随后正式链路强制 `formal` preset、CPU8 单核串行、`off_timed`、500 样本/50 warmup，并以 `validate_l3_metadata()` 12/12 从真实 `config.json` 与 batch `summary-*.json` 校验（不解析 shell 文本），加 baseline-arm stall 反例检查。C1 verdict 因此输出 `INCONCLUSIVE / STALE_OR_INVALID_EVIDENCE`，`consumed_evidence` 止于 `correctness`、`missing_evidence=["microbenchmark"]`、`skipped_stages=["e2e"]`，`micro.execution_status=invalid`、`recollect_required=true`（`acceptance-runs/c4-08-patch001-l4/verdict.json`、`experiments/phase-f/RESULTS.md`）。D1 重采的 `ab-patch002-v2` 同样 12/12 通过且 `baseline_arm_stall_confirmed=false`，才被引擎消费。

## 5. 为什么 Memory ON 跳过检索是 P0 有效性 bug？

C-6/Phase E v4 中，Memory ON 臂 15/15 次自动检索被跳过，而 Memory OFF 臂仍有 6 题读取经验库（`项目书.md` Phase G；`experiments/agent/PHASE_E_RESULTS.md`）。这意味着“有无经验检索”的自变量根本没有按设计生效，两臂都可能接触或未接触经验，A/B 对比测的不是 Memory 效果，属于**实验处理失效**，因此 v4 全部降级为开发实验、不作正式结论。修复包括：从公开任务描述/元数据构造 query（禁止读 oracle），自动检索经 `orchestrator._retrieve_memory` 独立执行并写 `memory_retrieval_audit.json`（query、query_sha256、db_sha256、命中列表、耗时），Memory OFF 移除检索/保存工具并禁止经验库访问，条件审计器把违规标为 `INVALID_EXPERIMENT` 隔离。修复后 G-01 pilot 16/16 VALID、Memory OFF 零检索、Memory ON 4/4 命中进入上下文（`experiments/agent/PHASE_G_PILOT_REPORT.md`），G-02 180/180 有效、0 `INVALID_EXPERIMENT`。

## 6. “描述性”和“统计显著”的区别是什么？为什么 G-02 不下显著结论？

描述性数字回答“这份已跑样本上观察到多大差异”，显著性推断要求样本可视为来自总体的独立抽样且有预设检验。G-02 只有 15 个冻结任务，且 15 题全部经历过开发调试（10 dev + 5 声明 held_out，不是真正未触碰保留集），每题 3 次重复在同一任务内高度相关，需按 `task_id` 聚类（15 clusters、4000 次 paired bootstrap、seed 42）。因此 `agent-runs/g02-real/G02_RESULTS.json` 的 `small_sample_note`/`dataset_split_note` 明确写明 CI 仅为描述性不确定性、不作显著性或因果宣称：例如 full vs base 均值 Δ +6.47、聚类 CI95 [+0.98, +12.04] 下界为正，仍只报告为描述性区间；2×2 主效应 Memory +5.595、Skills +0.865、交互 −0.31 同理。

## 7. cProfile 开销和正式性能测量如何区分？

Profiling V2 在 Fresh Prefill / Decode / Mixed 三场景每次重建 Scheduler，9 进程全部 `exit=0`，但 cProfile 使 `schedule()` cumtime 膨胀 **2.56× / 2.66× / 3.51×**；mixed 场景曾有 27.5% 被识别为停顿归因失真，所以 `skills/gpu_profiling_analysis/SKILL.md` 明确 `measurement_class="cprofile_instrumented_diagnostic_only"`、`measured_speedup_pct` 恒为 `null`，cProfile 只用于热点排序（`pct_of_schedule_time = tottime / schedule() cumtime * 100`）。正式 GPU 瓶颈由 Nsight Systems CUDA 跟踪 + SQLite 导出（`profile_report.summarize_profile()`）支撑，正式性能收益由 A/A 校准后的配对 L3/L4 判定（`experiments/phase-f/RESULTS.md` §4、§6）。

## 8. 源码身份绑定具体怎么做，防止“测的不是候选代码”？

每个候选在 `candidate-workspaces/` 隔离并绑定 `candidate_id`、`attempt`、`patch_sha256`、`resulting_source_sha256`（D1 为 `2f381a06…` / `f3feed25…`）。L1 构建身份探针与 manifest 一致；L4 serving wrapper 用 `IOA_CANDIDATE_SOURCE` + `sitecustomize.py` + `IOA_EXTRA_MODULES` 证明真实 EngineCore 进程加载的 `scheduler.py` 与 `kv_cache_manager.py` 路径和 SHA-256，24/24 臂 `identity_ok=true`，`validate_l4_pairs` 同时校验 workload SHA、配对唯一性与 11 项指标完整有限（`experiments/phase-f/RESULTS.md` §2–§3、`verdict.json` 的 `anti_contamination_checks`）。早期 24 臂未绑定身份的实验结果显式降级为 `EXPLORATORY_NOT_IDENTITY_BOUND`，不进入正式判定。

## 9. L4 为什么改成“逐配对改善率中位数”，而不是臂中位数比值？

版本化复评前，`POLICY_VERSION_DIFF.md` 与 `evaluation/acceptance_policy_v2.json` 的 `l4_pair_statistics` 把主判定改为：每负载先按指标方向计算 3 个独立配对的带符号改善率，再取中位数，最差负载取 `min`；`baseline_medians`/`candidate_medians` 原始 3 臂中位数保留供独立复算，但不再比值进入 verdict。原因是配对级抖动很大：D1 E4 的 `p50_ttft_ms` 单对出现 +18.086% 与 −20.53%，臂中位数比值会掩盖配对内方差与异常配对；逐配对中位数对离群配对稳健且与 L3 配对口径一致。同样 24 臂原始数据，D1 判定从原始 `INCONCLUSIVE / NO_E2E_GAIN`（best hard −0.207%）变为版本化 `PERFORMANCE_TRADEOFF / SOFT_REGRESSION`（E2 吞吐 −1.133%），两个 verdict 都是引擎直接输出。

## 10. 串行注入校准的作用是什么？

`experiments/microbenchmark/c4-07-serial-calibration.json` 在 S4 上向正式串行链路注入 spin 0/7/37/111µs，实测中位改善 −1.406% / −1.524% / −5.483% / −16.233%。3.5% 容差把 C0/C1 判 `WITHIN_TOLERANCE`、C2/C3 判 `REGRESSION`。这是**反例校准**：证明测量链路不仅能“不误报加速”，也确实能捕获已知量级的真实退化；并行旧数据标 `INVALID_FOR_ACCEPTANCE`，不与正式串行数据混用。

## 11. 四个 Skills 怎么保证是“可执行”而不是自然语言建议？

每个 Skill 有 `SKILL.md`、独立 CLI `run_skill.py`、输入输出 `schema.json`，以及由真实归档产物生成的 `example.json`/`example_output.json`，统一输出结构化 JSON：`Benchmark Result Interpretation` 调真实 `ioa/compare.py` 与 `performance_comparison.py`，读冻结策略并拒绝不兼容负载、把 16 请求运行标 `FLOW_CHECK_ONLY_NOT_PERFORMANCE_CLAIM`；`Correctness Regression` 调 `ioa/correctness.py`/`correctness_faults.py`，先校验数据集 SHA-256 与模型身份，对比 `token_ids`/`logprobs`/`finish_reason`/样本 ID 并验证六类故障注入；`GPU Profiling Analysis` 分离 cProfile 开销并检测停顿归因失真；`Inference Bottleneck Diagnosis` 消费 Skill 3 输出与 H1 线性模型，拒绝未实测提速宣称（`UNMEASURED_SPEEDUP_CLAIM_REJECTED`）。28 项专项测试 + 全量 `python3 -m unittest discover -q` 通过（`项目书.md` Phase D、`skills/README.md`）。

## 12. G-02 的 2×2 因子结果如何解读？为什么交互是负的？

`agent-runs/g02-real/G02_RESULTS.json` 的 `factorial_2x2`：四臂 `raw_score` 均值 base 85.38、memory_only 91.13、skills_only 86.40、full 91.84；Memory 主效应 +5.595，Skills 主效应 +0.865，交互 −0.31。描述性解读：主要差异来自 Memory 检索；Skills 单独有小幅正向差异，但在叠加 Memory 后未产生正向协同（交互约 −0.31，接近零到轻微负向）。结合分类指标，Memory ON 臂 `recovery_rate` 100% 而 base 44.44%，但 `format_compliance` 从 97.78% 降到 93.33%，说明不是单向收益；且交互本身受 n=15 与开发调优限制，不作因果解释或显著性宣称。

## 13. 简历上这三版怎么写，口径边界在哪里？

详见 `docs/RESUME_VARIANTS.md`：AI Infra 突出 L1–L4、身份绑定、A/A 噪声带与 D1 诚实 tradeoff；Agent Development 突出 Tool Registry/状态机、4 Skills、P0 有效性修复与冻结 manifest/attempt ledger；LLM Evaluation 突出 oracle 分离、条件审计、聚类 bootstrap 与 2×2。共同禁区：不写“提升 vLLM 性能 X%”“D1/C1 已合并”“统计显著/因果有效”“API 花费 $X”（`actual_cost_usd=null`，只能报 8,674,867 输入 + 1,693,219 输出 token、1629 次 LLM 调用、≈3.16 h 墙钟），不把 15 个开发调优任务说成 held-out。

## 14. 如果有真正未参与调试的保留集（G-03），你会怎么做？

先冻结新任务集与独立 oracle，确保任务描述、评分脚本、经验库快照、Skills 内容在打开 Agent 前确定且参与调试过程零接触；沿用 `campaign_manifest.json` + 逐文件 `source_manifest.json` + `execution_mode=real` 身份隔离、条件审计器与不可变 `attempt_ledger.json`，保持 2×2 四臂和固定种子平衡块；按 `task_id` 聚类报告 paired bootstrap 与 2×2 交互，并单独报告 dev/新 held-out/整体与成本字段（未知仍记 `null`）。只有在新保留集上重复验证后，才讨论经验迁移与泛化结论，这正是 `experiments/agent/PHASE_G02_RESULTS.md` 与 `项目书.md` 中 G-03 的定位。

## 15. 项目里有哪些反例与可靠性测试，如何防止“自己给自己发通行证”？

多层反例：串行注入 C2/C3 必须判回归（`c4-07-serial-calibration.json`）；6 类正确性故障注入必须全部检出（`skills/correctness_regression/`）；条件审计器把 Memory ON 多次检索（首轮 pilot `memory_only/T03` 3 次检索）标 `INVALID_EXPERIMENT`（`PHASE_G_PILOT_REPORT.md`）；G-01.6 四项故障模拟——SIGKILL 中断后 `--resume` 30/30 且账本不重复计数、60k 失败 + 45k 成功累计 105000、Real 误用 Mock 目录在零 API/GPU 下拒绝、修改 `agent/controller.py` 触发 `source_manifest_sha256_mismatch`（`PHASE_G016_REPORT.md`）。评测器侧 oracle 事实与模型分离、拒绝编造与共享提示词泄题（移除 T07 具体参考答案）。最终 chunge `Ran 369 tests, OK (skipped=3)`。

## 16. 项目当前最大的局限是什么？如果继续做，优先级怎么排？

最大局限是**没有产生可接受的端到端性能优化**（C1 L3 污染未重采、D1 仅局部 win 且 E2 软退化，两个 Patch 均保留基线），以及 **G-02 的 15 题都是开发调优任务、费用未知**。优先级：① 建真正未参与调试的 G-03 保留集并重跑 2×2，检验 Memory 与 Skills 的泛化；② 若要继续优化，先重采 C1 的 L3 证据或在严格身份绑定与 A/A 校准下找新候选，不以调阈值换 verdict；③ 补完经验迁移实验、完整 Docker 部署说明与可复现 Demo（`项目书.md` 未勾选项）。所有历史失败与降级记录保留，不覆盖原始 verdict。

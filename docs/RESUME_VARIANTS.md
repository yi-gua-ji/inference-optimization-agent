# 简历项目描述：三个岗位版本

项目名称：Inference Optimization Agent（vLLM 推理优化与 Agent 评测平台）。以下所有数字可追溯到 `docs/TECHNICAL_REPORT.md` 所列真实归档产物；面试口径统一为“完成受控验收闭环与实验有效性修复，未宣称性能优化成功或统计显著”。

## (a) AI Infra 方向

- 在 RTX 4090 上基于 vLLM 0.10.2（pinned commit `01efc7ef781391e744ed08c3292817a773d654e6`）与 Qwen3-8B BF16，完成 2 个真实 Scheduler 源码 Patch 及 L1–L4 四级验收：L1 上游 46 项调度器测试 + 针对性回归通过，L2 8 场景×100 Golden 与 100 条模型输出对比 0 token mismatch，L4 24/24 臂源码 SHA-256 身份绑定。
- 构建 A/A 噪声带与串行注入校准（spin 0/7/37/111µs → −1.406 / −1.524 / −5.483 / −16.233%，3.5% 容差正确捕获后两档回归）；D1 局部 S7-D +5.925% 超过 4.266% 注册噪声带，但 E2 `output_throughput` −1.133%，版本化判定 `PERFORMANCE_TRADEOFF / SOFT_REGRESSION`，按策略 `DO_NOT_MERGE_KEEP_BASELINE`。
- 用 Profiling V2 分离 cProfile 开销（2.56×–3.51× 膨胀，仅用于热点排序，正式性能测量依赖 A/A 校准的配对 L3/L4）；chunge 服务器全量 369 项单元测试通过。

English one-liner: Built L1–L4 acceptance with source-SHA identity binding and A/A-calibrated noise bands for real vLLM scheduler patches; D1 showed a +5.925% local win but −1.133% E2 throughput tradeoff and was deliberately not merged.

**口径边界**：不得写“性能提升 X%”“加速 vLLM”“合并 D1/C1”；两个 Patch 均未达 ≥5% 端到端收益，cProfile 不是正式性能测量；不得虚构 API 费用或 GPU 节省金额。

## (b) Agent Development 方向

- 构建 Tool Registry（11 工具）+ 13 状态任务状态机 + SQLite 经验库，落地 4 个可执行 Skills（Benchmark Result Interpretation / Correctness Regression / GPU Profiling Analysis / Inference Bottleneck Diagnosis，28 项专项测试，真实归档示例与结构化 JSON 输出）。
- 修复 C-6/Phase E 的 P0 实验有效性缺陷（Memory ON 自动检索跳过 15/15、Memory OFF 读取经验库），建立 2×2 四臂条件审计、冻结 `campaign_manifest.json` 与 174 文件 `source_manifest.json`、不可变 `attempt_ledger.json`、180 次 Mock + 4 项故障模拟；chunge 全量 369 项测试通过。
- 完成 G-02 真实 180 次 DeepSeek Flash 评测（180/180 有效、0 `INVALID_EXPERIMENT`）：base / memory_only / skills_only / full 通过率 48.89% / 75.56% / 60.00% / 75.56%，2×2 主效应 Memory +5.595、Skills +0.865、交互 −0.31（描述性）。

English one-liner: Built a tool-registry Agent with 4 executable Skills and repaired a P0 validity bug (15/15 skipped retrievals) via frozen manifests, condition auditing, and an immutable attempt ledger across 180 valid runs.

**口径边界**：不得称“Memory/Skills 显著提升成功率”或作因果归因；15 题均参与开发调试（10 dev + 5 声明 held_out），不是真正保留集；v4 已降级为开发实验不作正式 A/B 结论；token 8.67M 输入 + 1.69M 输出、1629 次调用、≈3.16 h 墙钟，`actual_cost_usd=null`，不得编造美元费用。

## (c) LLM Evaluation 方向

- 设计独立评测层：oracle 冻结事实与模型输出分离、`raw_score`/`veto_triggered`/`veto_reasons` 分离、七类分类指标、严格 `(task_id, repeat)` 配对与跨版本污染校验；G-02 实现 180/180 有效、0 `INVALID_EXPERIMENT`、0 重复/缺失/额外格、0 Mock 混入。
- 建立 task_id 聚类 paired bootstrap（15 clusters、4000 次重采样、seed 42）+ 2×2 因子分解；配对 `raw_score` Δ 均值 +5.76 / +1.02 / +6.47，full 描述性 CI95 [+0.98, +12.04]，Memory 主效应 +5.595、Skills +0.865、交互 −0.31。
- 构建噪声与反例体系：串行注入 4 档校准、A/A 噪声带（S7-D 4.266%、S8-M 3.175%）、冻结软容差 1.0%（先于候选复评冻结）、`INVALID_EXPERIMENT` 条件审计器与 369 项单元测试。

English one-liner: Designed an oracle-separated evaluation harness with cluster bootstrap, 2×2 factorial decomposition, A/A noise bands, and invalid-experiment auditing across 180 valid runs.

**口径边界**：CI 是描述性不确定性区间，不是显著性检验；不得写“统计显著”“p<0.05”“因果有效”；n=15 为开发调优任务，真正 held-out 集属后续 G-03；费用与 `gpu_benchmark_calls` 均记 `null`，不得补写 0 或虚构单价。

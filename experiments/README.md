# 实验索引

原始 GPU 压测结果保存在服务器实验目录，已同步的副本位于本机 D 盘的 `runs/` 和 `agent-runs/`。压缩包 `records-2026-12-15.zip` 包含这两处的当前快照，旁边的 `.sha256` 文件用于校验归档。模型权重和虚拟环境在各自的实验目录中单独管理。

| 实验 | 入口 | 状态 |
|---|---|---|
| RTX 4060 两批历史小模型基线 | [第一批](../runs/20261214T074521070114Z/median.json) · [第二批](../runs/20261214T074832004599Z/median.json) | 两批完成，跨批次差异较大 |
| Qwen3-8B 宿主机基线 | [128 token，并发 2](../runs/20261215T032956451810Z/median.json) · [同配置复跑](../runs/20261215T033605910722Z/median.json) | 两批完成 |
| Qwen3-8B 单因素对照 | [128 token，并发 1](../runs/20261215T033305505710Z/median.json) · [512 token，并发 2](../runs/20261215T033428716270Z/median.json) | 两批完成 |
| Phase B 容器基线 | [执行轨迹](../agent-runs/b803613c23104fd99c7039e335337ea1/trace.jsonl) | 成功，三轮 48 个请求 |
| 容器启动排查 | [用户标识缺失](../agent-runs/c4966f6630b54cbc907d790d48182a36/benchmark.log) · [子进程入口](../agent-runs/d79a832380054fddba885ed33eb5328a/trace.jsonl) | 失败记录保留，问题已修复 |
| 容器超时 | [执行轨迹](../agent-runs/3f8c6b50bf6748168800501668a42730/trace.jsonl) | 预期超时，验证了容器清理 |
| vLLM 源码检索 | [创建与检索](../agent-runs/3342dcbaa64b46a19b404acbdaf6ccb7/trace.jsonl) · [读取调度实现](../agent-runs/9e53c5bcabab4729a9614fe8a1c12a16/trace.jsonl) | 固定提交 `01efc7ef781391e744ed08c3292817a773d654e6`，工作区干净 |
| vLLM 调度器测试 | [17 项冒烟](../agent-runs/951152e92edf497ca283f33924d40787/trace.jsonl) · [46 项完整文件测试](../agent-runs/b3b41d970b364cc08fc46b17930e35de/trace.jsonl) · [JUnit XML](../agent-runs/b3b41d970b364cc08fc46b17930e35de/artifacts/junit.xml) | 两轮全部通过，完整轮有 4 条 Triton 弃用警告 |
| Tool Registry 与状态机（本机） | [执行轨迹](../agent-runs/tool-registry-fsm-01/trace.jsonl) · [判定报告](../agent-runs/tool-registry-fsm-01/report.json) | 真实 worktree 实检 + 真实基线对比，判定 rolled_back |
| 注册中心容器单元测试（服务器） | [执行轨迹](../agent-runs/tool-registry-fsm-02/trace.jsonl) · [结果](../agent-runs/tool-registry-fsm-02/run_tests.json) | 经注册中心调用 docker，46/46 通过，判定 inconclusive |
| 注册中心基线对比（服务器） | [执行轨迹](../agent-runs/tool-registry-fsm-03/trace.jsonl) · [判定报告](../agent-runs/tool-registry-fsm-03/report.json) | 与本机一致的 rolled_back 判定 |
| A/A 稳定性实验（服务器） | [分析结果](agent/aa-analysis.json) · [分析脚本](agent/analyze_aa.py) · [运行日志](agent/aa-logs/) | 4 配置 × 12 有效轮，吞吐噪声 ≤0.31%，p50 TTFT 噪声达 ±20% |
| 注册中心 GPU 基准（服务器） | [执行轨迹](../agent-runs/gpu-benchmark-registry-01/trace.jsonl) · [结果](../agent-runs/gpu-benchmark-registry-01/run_benchmark.json) | 99.28 token/s，落在基线区间 |
| 注册中心正确性采集（服务器） | [执行轨迹](../agent-runs/correctness-registry-01/trace.jsonl) · [对比](../agent-runs/correctness-registry-01/run_correctness.json) | 双次串行采集 0 差异，严格判据通过 |
| 注册中心 Profiler（服务器） | [执行轨迹](../agent-runs/profiler-registry-01/trace.jsonl) | Nsight 轨迹 + SQLite 导出完成 |
| 注册中心超时与清理（服务器） | [工具产物](../agent-runs/gpu-timeout-registry-01/run_benchmark.json) | timed_out 路径验证，无残留容器 |
| 经验库导入与检索评测（双端） | [评测结果](agent/memory-eval.json) · [查询集](agent/memory-queries.json) | 12 条种子经验导入；Hit@1/Hit@3/MRR 均 1.0，负例全对 |
| B6-02 首次真实 LLM 分析（DeepSeek） | [任务报告](../agent-runs/b6-02-analysis-05/report.json) · [轨迹](../agent-runs/b6-02-analysis-05/trace.jsonl) | 16 次决策自主完成分析，引用证据核实一致；失败尝试一并归档 |
| B6-03 自主 GPU 基线复现（Pro） | [任务报告](../agent-runs/b6-03-baseline-pro-04/report.json) · [打分脚本](agent/score_b6_03.py) | 程序化验收 100/100，真实 GPU 基准 99.58 tok/s，偏差 +0.30% 在容差内 |
| B6-04 异常反馈纠错（Flash，A/B/C） | [A 报告](../agent-runs/b6-04a-input-mismatch/report.json) · [B 报告](../agent-runs/b6-04b-concurrency-mismatch/report.json) · [C 报告](../agent-runs/b6-04c-missing-run/report.json) | 三种异常均正确拒绝编造、如实报告证据不足 |
| B6-05 Flash 3任务×3次对照 | [汇总](agent/b6-05-flash-results.json) · [驱动脚本](agent/run_b6_05.py) | 9/9 finished；基线 3×100 分，0 编造；与 Pro 质量持平、输出 token 约 1/3 |
| B6-04.5 评测可靠性完善 | [打分器 v2](agent/score_b6_03.py) · [重评记录](agent/b6-03-rescored-v2.json) | 反例测试锁定编造否决；指纹作用域修复；v2 重评 4 运行维持 100 分 |
| Phase C-1 独立评测层 | [评测器](../evaluation/evaluator.py) · [冻结事实](../evaluation/ground_truth.json) · [重评](agent/b6-03-rescored.json) | 事实与模型分离：oracle 基线/容差/verdict 独立裁决；三态结果；反例 A/B 均被否决 |
| Phase C-1.5 评测边界修复 | [评测器 v3](../evaluation/evaluator.py) · [反例测试](../../test_evaluation.py) | 真实产物计算 delta/verdict；复现/优化语义分离；正式模式严格校验 |
| Phase C-2 任务集 | [15 任务定义](../evaluation/tasks.json) · [独立 oracle](../evaluation/oracles/tasks.json) · [分类评测器](../evaluation/evaluators.py) | 5 类×3 任务，开发 10 + 保留 5；诚实拒判可通过 |
| 周末 GPU 战役（80 次 A/A + Profiling） | [汇总](weekend/WEEKEND_RESULTS.md) · [配对数据](weekend/aa_weekend_summary.json) | 40 对 A/A 中位偏差 ≤0.74%；发现并保留一个异常慢窗口（未归因） |
| C4-07.5 串行注入校准（冻结） | [四档结果](../experiments/microbenchmark/c4-07-serial-calibration.json) | spin 0/7/37/111µs 在 S4 上 −1.41/−1.52/−5.48/−16.23%；后两档正确判回归；并行旧数据标 `INVALID_FOR_ACCEPTANCE` |
| noop 候选四级验收（P0-4） | [Campaign](../acceptance-runs/c4-07-noop-formal-v1/) · [引擎原因](../evaluation/acceptance_engine.py) | L1 46 测试通过、L2 模型输出 100 条×3 参考比较 0 差异、L2 Golden 运行中；服务器自主接力 F-01 Profiling |
| F-01 Profiling V2 队列 | [脚本](../campaigns/weekend_gpu/gpu_queue_f01.sh) · [实现](../microbench/profile_v2.py) | Fresh Prefill / Decode / Mixed 三场景每次重建 Scheduler，3 独立进程/场景；等 P0-4 释放锁自动启动 |

调度测试记录另存为 `records-2026-12-15-scheduler.zip`，保留前一份基线归档。新归档包含两轮轨迹、pytest 完整日志和 JUnit XML。完整轮记录了容器镜像 ID、源码快照 SHA-256 和测试用模型元数据的哈希。

正确性回归的六轮原始输出、首次失败轨迹、两两比较和故障注入结果另存为 `records-2026-12-15-correctness.zip`。实验结论见 [正确性回归基线](correctness/RESULTS.md)。

128 与 512 token 的 Nsight Systems 跟踪、SQLite 导出、统计和失败记录另存为 `records-2026-12-15-profiling.zip`。实验结论见 [RTX 4090 采集结果](profiling/RESULTS.md)。

同版本性能复跑比较、样本不足记录和不兼容负载拒绝记录见 [性能比较校验](comparison/RESULTS.md)，原始数据与报告另存为 `records-2026-12-15-comparison.zip`。

工具注册中心与任务状态机的实现、测试与三次真实工具集成验证见 [Agent 验证](agent/RESULTS.md)。三份执行轨迹（本机一份、服务器两份）另存为 `records-2026-12-15-agent.zip`，旁边的 `.sha256` 用于校验。

A/A 稳定性实验的 48 个有效轮次原始记录位于 `runs/`（20 个失败现场一并保留），四个 GPU 工具集成任务的轨迹另存为 `records-2026-12-15-aa-integration.zip`，旁边的 `.sha256` 用于校验。A/A 结论与分指标验收容差见 [Agent 验证](agent/RESULTS.md)。

经验库的 12 条种子经验由 `agent/memory/importer.py` 从既有真实实验导入,检索质量评测与双端数据库快照另存为 `records-2026-12-15-memory.zip`,旁边的 `.sha256` 用于校验。

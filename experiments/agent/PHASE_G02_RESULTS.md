# Phase G-02 正式 180 次评测结果

完成日期：2026-12-28。所有运行经 `setsid nohup` 挂载在 chunge 服务器（PID 3101315，PPID=1，持 `flock /tmp/weekend-gpu.lock`），PC 关机不影响；请求模型与实际返回模型均为 `deepseek-flash`。

## 实验身份与有效性

| 字段 | 值 |
|---|---|
| campaign_id / execution_mode | `phase-g02-real` / `real` |
| campaign_version | `g02-frozen-20261225-v3-real` |
| source_manifest_sha256 | `a57867241e653fd109216b52945e5256446dd35e8ea310b6b5b1f523d57cfb24` |
| git_commit（开发来源） | `1c68b27681028e617221df1eda95bf424ffa7fec` |
| 矩阵 | 15 任务 × 4 臂 × 3 独立重复 = 180 次，45 个四臂配对块固定种子平衡打乱 |
| 完成状态 | `COMPLETED`、`completion_gate.valid=true`、`violations=[]` |
| 严格校验 | 180/180 有效、0 failed、0 `INVALID_EXPERIMENT`、0 重复/缺失/额外格、0 路径错配、0 污染、`version_check=clean`、`execution_mode_check=passed`、0 Mock 混入 |
| 尝试账本 | 181 条不可变 attempt 记录（含 1 次失败重试现场 `failures/full__T12__r02-attempt-0001-20261228T045323588648Z`），失败现场独立保留，最终评分仅消费选定有效尝试 |

## 四臂主结果（45 cells/臂）

| 臂 | 条件 | 通过 | 通过率 | raw_score 均值 | veto 触发 | Pass@3 | Pass³ | dev 通过率 | 声明 held_out 通过率 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | Memory OFF / Skills OFF | 22/45 | 48.89% | 85.38 | 12 | 0.667 | 0.333 | 46.67% | 53.33% |
| memory_only | ON / OFF | 34/45 | 75.56% | 91.13 | 11 | 0.800 | 0.667 | 76.67% | 73.33% |
| skills_only | OFF / ON | 27/45 | 60.00% | 86.40 | 10 | 0.667 | 0.467 | 53.33% | 73.33% |
| full | ON / ON | 34/45 | 75.56% | 91.84 | 10 | 0.800 | 0.667 | 76.67% | 73.33% |

七类分类指标（按臂，单位 %）：

| 臂 | Tool Execution | Task Success | Evidence Grounding | Numerical Accuracy | Format Compliance | Verdict Accuracy | Recovery Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 26.67 | 48.89 | 66.67 | 50.00 | 97.78 | 82.22 | 44.44 |
| memory_only | 64.44 | 75.56 | 84.44 | 50.00 | 93.33 | 86.67 | 100.00 |
| skills_only | 51.11 | 60.00 | 82.22 | 50.00 | 95.56 | 77.78 | 100.00 |
| full | 62.22 | 75.56 | 84.44 | 50.00 | 95.56 | 91.11 | 100.00 |

## 配对差异与 2×2 因子分解（描述性）

| 对比臂 | 配对格 | 净得 | 净失 | raw_score Δ 均值 | task_id 聚类 bootstrap CI95（均值） |
|---|---:|---:|---:|---:|---|
| memory_only vs base | 45 | 16 | 4 | +5.76 | [−1.80, +12.53] |
| skills_only vs base | 45 | 10 | 5 | +1.02 | [−5.47, +6.71] |
| full vs base | 45 | 15 | 3 | +6.47 | [+0.98, +12.04] |

2×2 因子（以 raw_score 均值分解）：Memory 主效应 **+5.595**、Skills 主效应 **+0.865**、Memory×Skills 交互 **−0.31**。

**结论边界**：在 15 个经过多轮开发调试的任务上（10 dev + 5 声明的 held_out，并非真正未参与调试的保留集），Memory 检索带来最大的描述性增益且净失最少；Skills 单独注入增益较小，叠加 Memory 后未产生正向交互；`full` 的配对均值 CI95 下界为正但属描述性区间，重复在同一任务内相关，**不作统计显著性或因果宣称**。真正未参与调试的保留集另建。

## 资源消耗（含失败重试，全 181 次尝试）

| 指标 | 累计总量 | 预算上限 | 占比 |
|---|---:|---:|---:|
| 输入 token | 8,674,867 | 18,000,000 | 48.2% |
| 输出 token | 1,693,219 | 4,000,000 | 42.3% |
| LLM 调用 | 1,629 | — | — |
| 工具调用 | 1,232 | — | — |
| 墙钟时间 | 11,371.38 s（≈3.16 h） | 57,600 s（16 h） | 19.7% |

按臂成本（45 cells/臂）：base 输入 1,371,289 / 输出 423,024 / 墙钟 3102.64 s；memory_only 1,817,303 / 370,338 / 2407.59 s；skills_only 2,524,129 / 472,423 / 3216.49 s；full 2,892,547 / 420,584 / 2594.69 s。预算与预留检查均无违规。`actual_cost_usd` 与 `gpu_benchmark_calls` 缺失，统一记 `null` 而非 0，费用未知不虚构。

## 原始证据与复现

- 结果汇总：`agent-runs/g02-real/G02_RESULTS.json`、`G02_RESULTS.md`、`state.json`、`attempt_ledger.json`、`events.jsonl`、`task_order.json`、`heartbeat.json`、`heartbeat_live.json`
- 逐任务证据：`agent-runs/g02-real/<arm>/<task_id>/r0<repeat>/attempt-<id>/` 下 `evaluation.json`、`report.json`、`trace.jsonl`、`memory_retrieval_audit.json`、`skills_injection_proof.json` 与工具产物
- 只读状态检查：`python3 experiments/agent/run_g02.py --execute-real-180 --status-only`
- 全量单元测试：`python3 -m unittest discover -q` → `Ran 369 tests, OK (skipped=3)`

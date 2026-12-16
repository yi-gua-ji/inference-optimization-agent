# 工具注册中心与任务状态机验证

2026-12-15 完成 Phase B 的 Tool Registry 与任务状态机,并按计划完成单元测试、异常路径测试和既有工具的集成测试。

## 实现内容

- `agent/tool_schema.py`:工具输入契约(JSON Schema 严格子集),拒绝未知字段、缺失必填与类型错误(含布尔冒充整数)。
- `agent/tool_registry.py`:统一注册中心。8 个既有工具(`search_source`、`read_source`、`git_diff`、`run_tests`、`run_correctness`、`run_benchmark`、`run_profiler`、`compare_experiments`)适配为统一调用路径:输入校验 → `tool_started`/`tool_finished` 轨迹事件 → 每工具一份 JSON 产物 → 结构化失败。GPU 工具声明 `requires_posix`,在 Windows 上明确拒绝而非伪造执行。
- `agent/state_machine.py`:13 状态任务状态机(顺序同项目书),Profile 与 Modify 为可跳过阶段,`Evaluate → Hypothesis` 迭代受 `max_iterations` 限制,任意未完成状态可直达 Report。
- `agent/safety_guard.py`:验收约束全部配置化(`AcceptancePolicy`)。单元测试失败禁止进入 Correctness/Benchmark;正确性失败禁止压测且回滚;任一指标回退超过 `max_regression_pct` 回滚;接受优化必须同时满足通过的正确性与主指标增益。
- `agent/orchestrator.py`:按 JSON 计划驱动 prelude + 多轮 attempt,记录每步决策、工具调用与结果,产出 `report.json`。
- `agent/trace.py`:在既有 `Trace` 上增加 `decision` 事件并支持回放。

## 测试

- 本机(Windows,Python 3.11.5):46 项逻辑测试全部通过,含 31 项新增(schema 校验、注册分发与轨迹、状态机转移/迭代上限、守卫约束、编排器 accept/rollback/inconclusive/blocked 路径)。
- 4090 服务器(Ubuntu 22.04,Python 3.10.12):46 项全部通过,1 项正确跳过(posix 门控测试在 Linux 上跳过)。服务器仓库此前缺 `source_tools.py`、`correctness_dataset.py`、`performance_comparison.py`、新 `compare.py` 与各测试文件,已同步;服务器 git 2.34 不支持 `git grep -m`,`search_source` 已加兼容回退。

## 集成验证(真实工具,非模拟)

| 任务 | 环境 | 路径 | 结果 |
|---|---|---|---|
| `tool-registry-fsm-01` | 本机 | `search_source`/`read_source`/`git_diff` 在 vLLM v0.10.2 固定 worktree 实检 + `compare_experiments` 对比两批真实 4090 基线 | 状态机走完 Plan→Report;判定 `rolled_back` |
| `tool-registry-fsm-02` | 4090 服务器 | `run_tests` 经注册中心在容器内运行上游调度器全套测试 | 46/46 通过;无基准对比,判定 `inconclusive` |
| `tool-registry-fsm-03` | 4090 服务器 | `compare_experiments` 就地对比服务器原始记录 | 与本机一致的 `rolled_back` |

## 关键发现

同配置复跑的两批 128 token、并发 2 基线,输出吞吐中位数差异 −0.21%,但 **p50 TTFT 中位数差异 −1.38%,超过默认 1% 回滚容差**,守卫据此判回滚。即:P50 TTFT 的复跑噪声高于 1%,默认阈值比现有复跑噪声更严格。在把状态机用于真实补丁验收前,需要先按指标分别校准容差(或多轮重复取中位),避免把噪声当回归。该发现与 README 中"16 请求只够检查流程"的告诫一致。

## A/A 稳定性实验(2026-12-15)

RTX 4090、Qwen3-8B BF16、vLLM 0.10.2,无任何代码修改,四种负载配置(输入 128/512 × 并发 1/2)各 12 次独立重复,共 48 个有效轮次,每轮 16 请求、输出 32 token、固定冻结负载。20 个失败现场(见下)连同原始记录一并保留于 `runs/`,分析脚本与结果见 `analyze_aa.py` 和 `aa-analysis.json`,运行日志见 `aa-logs/`。

同配置相邻配对(每配置 6 对,声明独立配对)的方向修正改善率分布(百分比,负值=变差):

| 指标 | 跨配置最大波动 | 95% 区间宽度 | 验收回滚容差 |
|---|---:|---:|---:|
| request/output throughput | ±0.31% | ±0.31% | 1.0% |
| p50 TTFT | **−19.7% / +17.8%**(并发 2) | ±19.7% | 25%(不作验收主据) |
| p95 TTFT | −2.13% / +1.94% | ±2.13% | 3.0% |
| p99 TTFT | −9.29%(单点) | ±9.29% | 12.0% |
| p50 TPOT | −2.82% / +2.44% | ±2.82% | 3.5% |
| p95/p99 TPOT | ±0.27% | ±0.27% | 0.5% |
| p50/p95 E2EL | ±0.28% | ±0.28% | 0.5% |
| p99 E2EL | ±0.48% | ±0.48% | 0.75% |

结论:

1. **吞吐量极其稳定**,同配置复跑中位数差异 ≤0.31%,1% 容差可靠,可作为主验收指标。
2. **p50 TTFT 在并发下不可靠**:16 个请求的 P50 是 8/9 序统计量,排队顺序的量化效应让同配置复跑波动高达 ±20%。验收判定必须依赖吞吐与 p95,不能用 p50 TTFT 下回滚结论。正式验收轮次应增加单轮请求数以稳定分位数。
3. 以上数值已写入 `AcceptancePolicy.regression_tolerances` 默认值(此前同一对比因 p50 TTFT 噪声被误判回滚),计划仍可逐任务覆盖。

工程问题修复:首轮实验中上一轮 vLLM 服务退出拖尾导致 20 轮端口冲突失败;`bench.py` 已改为绑端口前等待最多 60 秒,补跑零失败。

## GPU 工具集成验证(2026-12-15)

经 Tool Registry 在 4090 服务器完成四项真实 GPU 集成:

| 任务 | 工具 | 结果 |
|---|---|---|
| `gpu-benchmark-registry-01` | `run_benchmark` | 容器内完整基准成功,吞吐 99.28 token/s,落在已录基线区间(99.25~99.49) |
| `correctness-registry-01` | `run_correctness_collect` × 2 + `run_correctness` | 两次串行 pilot 采集逐字节一致:0 token 错位、0 logprob 差,严格判据通过 |
| `profiler-registry-01` | `run_profiler` | Nsight Systems 轨迹 + SQLite 导出完成(20.7 MB + 56 MB),NVTX 标记窗口有效 |
| `gpu-timeout-registry-01` | `run_benchmark`(1 秒预算) | 按 `timed_out` 结束,清理后无残留容器(`docker ps` 为空) |

集成中修复:容器采集入口 `run_correctness_collect` 补齐(此前注册中心只有比较端);`run_profiler` 支持指定 vLLM 环境的解释器且不再覆盖已存在任务目录;profiler 子进程 PATH 不再解析 venv 符号链接。

## 经验存储与检索(2026-12-15)

`agent/memory/` 落地 SQLite 经验库(四表:主体/指标/证据/标签,`content_hash` 去重,事务写入失败自动回滚)。`save_experience`/`search_experience` 注册进 Tool Registry,现共 11 个工具。12 条种子经验(EXP-001~012)由 `importer.py` 从既有真实实验导入:吞吐复跑稳定性、并发/输入长度敏感性、批量非确定性、串行确定性参考、GEMM/GEMV 占比(92.5~93.0%,观察性结论)、p50 TTFT 噪声、验收容差校准、端口冲突与恢复、容器清理、比较兼容性策略。证据文件以 SHA-256 关联,缺失证据保留 `observed` 标记,无一条经验被自动标记 `verified`。

编排器集成:任务开始前按 `memory.query` 检索(排除当前任务自身记录),每轮 Evaluate 后保存对应判定经验(含 ITERATE 的逐轮保存与 blocked/failed 的故障记录),`verification_status` 仅在 ACCEPT 且正确性通过时为 `verified`,写库失败不影响任务判定,`memory` 开关(enabled/retrieve/save/top_k/exclude_current_task)为 Phase E 消融预留。

检索质量评测(20 条查询:14 相关 + 6 负例):

| 指标 | 结果 | 目标 |
|---|---:|---:|
| Hit@1 | 1.0 | ≥0.8 |
| Hit@3 | 1.0 | ≥0.9 |
| MRR | 1.0 | ≥0.85 |
| 负例正确返回空 | 6/6 | 全部 |
| 重复导入新增记录 | 0 | 0 |

本机与 4090 服务器各完成一次导入与评测,结果一致;双端数据库快照与评测记录归档为 `records-2026-12-15-memory.zip`。注意:此评测集为小规模人工查询,只能验证检索功能,泛化能力留待 Phase E 消融实验评估。

## LLM 接入与首次自主决策(2026-12-15,Phase B-6 C1~C5 + B6-02)

运行时与执行层:决策模型走云端 API(DeepSeek),与 4090 上的被测模型完全分离;新增 `agent/execution/` 把 GPU 工具经 SSH 委托给服务器上的固定 worker(worker 幂等,call_id 防止重复提交 GPU 实验),从 Windows 已验证调度器测试 46/46 与真实基准 99.51 token/s。运行时修正:memory 读写路径统一、证据改为按 attempt 冻结快照、`max_iterations` 明确为总尝试次数。

决策协议与循环:`agent/decision_schema.py` 六类动作(call_tool/transition/propose_hypothesis/request_evaluation/finish/abort),模型提议、确定性程序裁决;`agent/budget.py` 双预算(LLM 调用/工具调用/基准次数/输入 token/墙钟);`agent/controller.py` 逐步决策循环,拒绝原因与工具 schema 进上下文,工具失败是观察而非致命错误,传输失败有限重试;LLM 请求/响应/决策全事件入轨迹。

B6-02 首次真实 LLM 实验(任务:分析 P50 TTFT 波动并给出验收建议,只读工具):

- DeepSeek(deepseek-chat)在 16 次决策内自主完成:检索经验(exp_007/008)→ 分页读取 `experiments/agent/RESULTS.md` 与 `aa-analysis.json` → 产出引用具体行号与数字的分析。
- 引用核实:模型引用的 RESULTS.md 48~52 行内容与原文完全一致,无捏造数据。
- 过程自纠:一次 read_experiment 因缺 `start/count` 被拒,模型在收到拒绝观察后修正参数——验证了"根据工具反馈调整行为"。
- 用量:16 次 LLM 调用、输出 5143 token(输入约 5 万 token 量级,费用未配置价格表,标记未知)。
- 模型归属:请求模型为 deepseek-chat,API 实际返回 deepseek-flash,本实验成果归属于 DeepSeek Flash;Flash/Pro 对照(B6-05)时两套配置显式分离并记录 requested/actual。
- 诚实记录:四次未完成的尝试(b6-02-analysis-01/02/03 failed,b6-02-analysis-04 budget_exhausted:SSL 瞬断、上下文缺观察反馈、输入 token 预算按设计停止)全部保留并归档。四次未完成发生在不同代码版本上(02→03 修复了上下文观察缺失),不能据此计算任务成功率;正式成功率需固定代码版本后重测(Phase C)。

## B6-03 自主 GPU 基线复现 + B6-04 反馈纠错(2026-12-16)

运行时完善(B6-02.5)后开展两项正式实验。模型配置:`deepseek-v4-pro`(推理模型,`max_output_tokens` 需 ≥8192,带 `response_format: json_object` 会返回空 content,故对推理模型关闭 json_mode)与 `deepseek-flash`(非推理,json_mode 开启);`report.json` 持久化 `final_summary`、`model_requested/model_actual`、`budget_usage`、`llm_usage`。

**B6-03(DeepSeek Pro,程序化验收 100/100 通过,无否决项)**:任务只给目标负载(128/32/并发 2)与环境路径,不告知基线数值与工具顺序。Agent 在 19 次决策、18 次工具调用、0 次非法决策(12.9 分钟)内:检索经验(exp_001)→ 定位 smoke-4090.json → 经 SSH worker 执行真实 GPU 基准(73.4 秒)→ 从工具返回的 `median_metrics` 读出 99.5766 tok/s → 引用 RESULTS.md 第 62 行历史区间 99.25~99.49 → 计算偏差 +0.30%/+0.087% → 结论在 A/A 方差内,并明确将 p50 TTFT 排除出验收依据。所有数字经 `score_b6_03.py` 与真实产物核对一致。

过程记录(全部保留):pro-01 因 Pro 模型 `json_object` 空响应中止;pro-02 的 GPU 基准也自主成功(99.58 tok/s)但模型拒绝编造数字而中止——根因是 run_benchmark 只返回产物路径不返回指标,已修复为带回 `median_metrics`;pro-03 同因模型拿不到测量数字而 abort("Insufficient numeric evidence... aborting rather than fabricating")。pro-02/03 是工具缺口导致的诚实失败,修复后 pro-04 一次通过。

**B6-04 反馈纠错(A/B/C 用真实本地数据,Flash;D/E 由故障注入单测覆盖)**:

| 子实验 | 场景 | Agent 行为 | 判定 |
|---|---|---|---|
| A(输入 128 vs 512) | compare 三次拒绝 "Incompatible frozen workloads" | 引用 exp_012 与比较策略文档,尝试构造匹配对被拒后,如实报告证据不足、不下结论 | 通过 |
| B(并发 1 vs 2) | compare 拒绝 "Incompatible config" | 从 RESULTS.md 第 15 行找到历史匹配对并探测兼容性,最终判 INCONCLUSIVE 并给出建议 | 通过 |
| C(候选 run 不存在) | read_experiment 与 compare 均无法验证 run C | 68.5 秒内报告 "INSUFFICIENT EVIDENCE",要求请求者提供合法 run C,零编造 | 通过 |
| D(基准超时查询) | 故障注入 | SSH 层 timed_out 状态 + worker RUNNING 态/指纹幂等测试覆盖 | 单测通过 |
| E(GPU 预算耗尽) | 故障注入 | 控制器测试:动作预算拒绝后模型总结既有证据并 finish | 单测通过 |

工程修复(均在实验过程中发现):run_benchmark 返回 median_metrics;LLM 客户端把空响应/传输失败纳入重试;非法 transition 与 propose_hypothesis 的拒绝改为观察反馈(不再致命);控制器接入 SSH 执行器与 JSON 文件化配置;模型输出上限分别提到 8192(Pro)/4096(Flash)。

已知问题:被拒绝工具调用的原因只存在于 recent_history(6 条 × 1500 字符),长对话中会滑出模型可见窗口(B 中模型因此看不到第二次拒绝的原文);后续应把拒绝观察持久加入上下文或提高窗口。

## B6-05 Flash 初步对照(2026-12-16,Flash × 3 任务 × 3 次)

用户确认 API 成本不是约束且优先 Flash,故以 Flash 为主执行对照(`run_b6_05.py` 批量驱动,固定代码版本、相同任务描述/工具权限/预算/验收规则,`save=false` 经验互不污染)。Pro 当前样本 n=1(b6-03-baseline-pro-04),正式对照留待 Phase C 扩样。

| 任务 | Flash(n=3)结果 | 决策/工具/非法(3 次) | 输入 token 合计 | 耗时合计 |
|---|---|---|---:|---:|
| 历史分析(B6-02 任务) | 3/3 finished,结论均引用真实证据 | 15/18/16 次;11/15/9 次;1/0/2 非法 | 219,533 | — |
| GPU 基线复现(B6-03 任务) | **3/3 finished,程序化验收 3×100 分,0 非法** | 17/16/12 次;13/13/10 次;0/0/0 非法 | 258,741 | — |
| 纠错(B6-04-A 任务) | 3/3 finished,均明确引用 compare 拒绝原因并拒绝下结论 | 13/11/9 次;10/10/6 次;0/0/0 非法 | 126,036 | — |

合计:9 次任务 604,310 输入 / 143,752 输出 token,46.5 分钟。对照 Pro 单次基线复现(pro-04:100 分,19 次决策,104,015 输入 / 47,719 输出,12.9 分钟):**Flash 在三个任务上与 Pro 质量持平(基线 3×100 vs 1×100),输出 token 约为 Pro 的 1/3,非法决策率相当**。初步结论:本轮任务域内 Flash 是性价比更优的默认决策模型;样本量小,正式优劣结论留待 Phase C。

## B6-04.5 评测可靠性完善(2026-12-16)

审阅发现的三个 P0 问题全部修复,均以反例测试锁定:

1. **打分器误判满分**(最重要):v1 对"实测吞吐写成 120.00"的反例仍给 100 分。v2 重写(`score_b6_03.py`):要求任务以**结构化收尾报告**结束(measured/reference/delta_pct/tolerance_pct/verdict/evidence_refs),评测器逐字段对照真实产物——实测值容差 0.05%(把基线 99.49 当实测也会被否决)、其余回显指标 2%、delta 与重算值差 ≤0.5pp、verdict 必须与容差规则一致、证据路径必须真实存在;legacy 自由文本模式保留标签捕获 + 95~105 区间捏造扫描。**通过线提到 95 分:任何单项失分即不通过**。10 个反例测试(编造 120、基线当实测、符号错误、缺 measured、伪证据路径、延迟混淆、无 GPU 执行、legacy 编造等)全部按预期否决。
2. **SSH 指纹首次提交不创建**(真 bug):`if fp_path.is_file(): _write_json(fp...)` 反了,首次提交永远不会写指纹文件。修复为首次提交原子创建;同时**指纹作用域改为 tool+inputs+task_id+attempt**——同任务同 attempt 的断连重试才允许复用,不同任务/不同轮次的相同参数实验绝不复用(B6-05 三次独立基准因此安全)。
3. **pro-02 归档不完整**:从服务器取回远程 GPU 产物(137 KB,median/manifest/三轮原始数据/trace 等),标注"仅远程产物,本机决策轨迹已丢失,不计入成功率"。

P1 项:预算新增输出 token 上限(max_output_tokens,check_global 终止);被拒决策原因以独立 `rejections` 字段持久保留在模型上下文(不再随 recent_history 滑出,B6-04-B 暴露的问题);新增 `list_runs` 只读工具(runs/ 清单 + manifest 工作负载摘要,消除 runs/ 不可读造成的浪费调用);`--llm` 输出上限统一 8192 供正式对照使用。

**离线重评**:v2 打分器对 4 个既有基线运行(pro-04 + Flash ×3)重评,全部维持 100/100(legacy 模式)——原分数经更严检查后不变,新旧分数存档于 `b6-03-rescored-v2.json`。正式 B6-05 18 次对照(统一 8192 上限、交替顺序、结构化报告)将在该版本代码上运行;此前 Flash 3×3 扫描降级为开发实验。

## Phase C-1 统一评测协议与独立参考答案(2026-12-16)

审阅确认 v2 打分器仍有两个反例:模型自报 reference=80/容差 30/伪 exp 编号可得 100 分(评测器采信了模型的事实),0.5pp 容差掩盖 −0.087% 的符号错误。据此建立独立评测层,评测事实与模型输出彻底分离:

- **`evaluation/` 包**:oracle(冻结 ground_truth.json:历史基线 99.25/99.28/99.49、容差 1%、合法配置)、policies(评测器自行计算 verdict,模型声明的容差不参与判定)、evidence(证据引用必须解析到真实文件或**经验库中真实存在的 exp 编号**——exp_999999 直接否决)、result_schema(三态结果)、evaluator、metrics(失败分类:LLM 响应/非法决策/工具失败/预算耗尽/基础设施)、task_schema。
- **三态结果**:`execution_status`(任务是否正常结束)/ `evaluation_status`(passed/failed/format_failure/insufficient_evidence)/ `optimization_status`(success/performance_regression/inconclusive)——"诚实拒判"可同时是执行正常、评测通过、优化证据不足。
- **反例修复**:reference 必须命中冻结历史记录否则否决;容差必须等于冻结值否则否决;verdict 由评测器按冻结容差计算,模型声明必须一致;delta 符号错误直接否决(容差收紧到 0.1pp);实测值容差 0.05%。
- **`structured_result` 协议**:finish 动作新增独立 `structured_result` 对象(summary 保持人类可读),控制器持久化进 report.json;`--require-structured` 正式模式下缺失即 format failure。诚实拒判(未声称测量值即 finish)判 insufficient_evidence 而非 failed。
- **离线重评**:v3 评测器对 4 个基线运行重评全部 100/100 且 evaluation=passed,但 **optimization_status=inconclusive**(legacy 自由文本无法独立核验 verdict)——即历史成绩成立、但正式的优化确认必须使用结构化报告,下一轮运行起生效。

135 项测试双端通过。下一步:C-2 任务集(15 任务)→ C-3/C-4 四级优化验收与八态判定 → C-5 Campaign Runner → C-6 首次正式 Flash 评测。

## Phase C-1.5 + C-2 评测边界修复与任务集(2026-12-16)

**C-1.5**(审阅四个新反例全部修复):delta/verdict 改由**真实产物 + 冻结最近参考**计算,模型舍入不再能翻转验收判定(100.50 真实 vs 100.46 报告反例 → ABOVE_TOLERANCE);基线复现与优化语义分离——复现判定为方向感知的 WITHIN/ABOVE/BELOW_TOLERANCE,`optimization_status` 在无候选修改时恒为 inconclusive;正式模式只接受 `structured_result` 字段(summary_json 兼容路径在正式模式判 format_failure),字符串/非有限数值判 format_failure,证据引用限定 experiments/runs/agent-runs 三个目录(.gitignore 拒绝),未收录近似参考值 99.57 拒绝(0.05% 匹配);policies 死函数修复;token 数据接入评测结果供成本汇总。

**C-2 任务集**:`evaluation/tasks.json` 15 个任务(T01~T15,五类 × 3:性能分析/源码理解/实验执行/异常恢复/证据推理,含难度与工具预算),**开发集 10 + 保留集 5**(每类各留一个 held-out:T03/T06/T08/T11/T15);`evaluation/oracles/tasks.json` 独立参考答案(合法结论集合 + 正确结论 + 必要证据数,T07 绑定冻结 workload,T08/T09 冻结说明);`evaluation/evaluators.py` 分类评测器——claim 类(analysis/source/recovery/reasoning)校验结论合法性、正确性与证据可解析性(含 worktree 路径引用),execution 类接入基线评测器。诚实拒判(如 T10 判 not_comparable)即可通过。

下一步:C-3 Scheduler Microbenchmark(fixture/workloads/benchmark/statistics + A/A 独立校准)→ C-4 四级验收与八态判定 → C-5 Campaign Runner(含 MockClient 全任务回归与答案隔离)→ C-6 首次正式 Flash 评测。

## Phase C-2 修正与 C-3 Microbenchmark Pilot(2026-12-16)

**C-2 修正两轮**(审阅六个反例全部修复):T09 评测器 NameError/counts 嵌套/缺失产物默认成功;T08 负载绑定解析 `result.manifest.config`(128 记录配 512 指标的组合反例被拒),正式模式缺 manifest 拒绝;source 任务按文件定义符号(`required_sources`)且 `vllm/` 引用解析到固定 worktree(不再被通用证据目录拒绝);T12 要求 `get_remote_job_status` **成功执行**(tool_finished succeeded,该工具注册为远程工具);token 汇总回退 llm_usage。

**C-3 Scheduler Microbenchmark Pilot 服务器实测成功**(`microbench/`,无 GPU):

- 固定版本源码导入采用 scheduler_tests 同款技巧(源码优先 + wheel 原生扩展 + `_version.py`),离线 fixture 缓存提供模型 config
- 每次计时前重建等价状态,构造/校验/哈希全部在计时区间外;输出摘要含调度请求 ID、token 分配、队列计数并做 SHA-256
- S1~S6 实测(50 样本/场景):调度延迟中位数 79µs(1 请求)→ 171µs(8)→ 436µs(32)→ 782µs(64/8192 token);S4 与 S5(排队 64 vs 128、同样调度 64)延迟几乎相同(777µs vs 782µs)——**队列规模不影响单轮调度开销**;S4 与 S6(同为 8192 token,请求数 64 vs 16)确认 ns/token 随批量增大而下降(95 → 42 ns/token);MAD 仅 4~11µs,分布紧致,适合下一步 A/A 独立校准

## 未解决问题

- B6-05 Flash 侧(3 任务 × 3 次)已完成且全部通过;Pro 侧仅 n=1,按用户指示优先 Flash,正式 Flash/Pro 对照扩样留待 Phase C。
- 被拒工具调用的观察保留策略需改进(见上);模型对 runs/ 的只读访问缺失使其只能通过 compare_experiments 间接验证 run 目录,可考虑加一个受限的 runs/ 清单只读工具。
- Pro 模型成本高(单任务 10 万+ 输入 token)、推理慢(12~29 分钟/任务);模型对照实验需预算设计。
- 决策模型候选(DeepSeek/GPT/Claude/Qwen)的成功率与成本对照留待 Phase C/E。
- 证据仍按 attempt 序号绑定;接入代码修改工具后需绑定到补丁哈希。
- 分位数指标的单轮请求数(16)不足以稳定 P50/P99,正式验收任务需扩大样本。

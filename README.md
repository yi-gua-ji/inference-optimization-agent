# Inference Optimization Agent

目标是让 Agent 在隔离环境中修改 vLLM，并用独立测试和多负载实验验证收益。原始范围见 [项目书](项目书.md)。

## 当前阶段（2026-12-25，Phase F 冻结 + Phase D 完成 + C-6/Phase E 评测完成）

真实 vLLM Scheduler 源码优化与统一验收闭环已完成，结论与原始数据见 [Phase F 冻结结果](experiments/phase-f/RESULTS.md)；四个可执行 Agent Skills 已按优先级实现并通过真实产物测试，见 [Skills 索引](skills/README.md)；15 任务集上 `deepseek-flash` 正式评测与经验/Skills 配对对照已完成，见 [C-6 / Phase E 结果](experiments/agent/PHASE_E_RESULTS.md)。

- **两个真实源码 Patch**：C1 `c1-coordinator-fastpath.diff`（coordinator 单 group 快速路径，L3 污染判 `INCONCLUSIVE / STALE_OR_INVALID_EVIDENCE`）与 D1 `d1-block-ids.diff`（增量缓存块 ID 构建，S7-D 局部 +5.925% 确认收益，E2 `output_throughput` −1.133% 软退化）。D1 版本化复评判 `PERFORMANCE_TRADEOFF / SOFT_REGRESSION`，策略动作 `DO_NOT_MERGE_KEEP_BASELINE`。
- **验收体系**：C4 四级（Build/L1 → Golden+100 条模型输出/L2 → 微基准/L3 → GPU E2E/L4）由统一 `AcceptanceEngine.judge_with_reason()` 判定并输出结构化判定原因；L4 主判定统一为逐配对改善率中位数，保留双臂原始指标供独立复算；D1 24/24 臂身份绑定通过。
- **冻结策略**：`evaluation/acceptance_policy_v2.json`（`v2-frozen-20261224`，软容差 `output_throughput 1.0%`、`p50_tpot_ms 1.0%`，硬回归 5.0%，`min_e2e_gain_pct 5.0%`）。S7-D/S8-M 由 10 对独立 A/A 确认实验注册（噪声带 4.266% / 3.175%），探索性 5 对数据仅作参考。
- **Profiling V2**：`microbench/profile_v2.py` 三场景（Fresh Prefill / Decode / Mixed），每次重建 Scheduler、只对 `schedule()` 启用 cProfile、逐样本 Golden 校验；`experiments/analysis/f01-hotspot-review.md` 与 `f02-patch-candidates.md` 记录热点复核与候选排序，cProfile 开销与正式性能测量严格分离。
- **Phase D Skills**：`skills/{benchmark_result_interpretation,correctness_regression,gpu_profiling_analysis,inference_bottleneck_diagnosis}/`，每个含 `SKILL.md`、可执行 `run_skill.py`、`schema.json`、由真实产物生成的输入/输出示例，28 项专项测试通过；调用真实工具并产出结构化结果，不虚构收益。
- **C-6 / Phase E 开发实验（已降级）**：v4 三臂 9/10/11 通过因 Memory ON 检索全部跳过、Memory OFF 仍可读取经验库而**不构成正式 A/B 结论**，原始记录保留；有效评测已进入 Phase G 四臂因子设计，见 [Phase G-01](experiments/agent/PHASE_G_PILOT_REPORT.md) 与 [PHASE_E_RESULTS.md](experiments/agent/PHASE_E_RESULTS.md)。
- **Phase G-01.5/01.6 正式运行器冻结**：`source_manifest.json`（174 文件 SHA-256）+ `campaign_manifest.json` 冻结身份，Mock/Real 模式隔离、干净重试目录与不可变账本、60 秒心跳；chunge 369 项测试 OK、独立目录 180 次 Mock 180/180 VALID、四项故障模拟与只读 preflight 通过，见 [PHASE_G016_REPORT.md](experiments/agent/PHASE_G016_REPORT.md)。真实 180 次 API 实验尚未启动，等待 Codex 审阅。
- **测试与归档**：服务器 `python3 -m unittest discover -q` → `Ran 304 tests, OK (skipped=3)`；归档 `archives/records-2026-12-25-phase-f.zip`（同名 `.sha256`），各 acceptance-runs 目录含 `SHA256SUMS`。
- **复现命令**（在 chunge 实验目录，所有执行均在服务器）：

```bash
ssh chunge "cd ~/experiments/inference-optimization-agent && source .venv/bin/activate && python3 campaigns/formal-v1/build_d1_verdict.py --out-dir acceptance-runs/c4-08-patch002-l4/v2-frozen-20261224 --l3-campaign acceptance-runs/c4-08-patch002/ab-patch002-v2 --l3-summary acceptance-runs/c4-08-patch002/ab_summary_v2.json --aa-noise acceptance-runs/c4-08-patch002/aa_noise_v2.json"
```

周末无人值守实验的详细结果与结论见 [WEEKEND_RESULTS.md](experiments/weekend/WEEKEND_RESULTS.md)。

## 在 GPU 服务器上运行

将项目代码同步到服务器的数据盘。先确认 GPU、数据盘空间和现有 vLLM 环境，再通过 `--model` 指向服务器上已有的 Hugging Face 格式模型目录。以下示例中的路径需要替换为服务器实际路径。

```bash
nvidia-smi
df -h .
python -m pip show vllm torch
python -m unittest -v
python bench.py --model /data/models/Qwen3-0.6B --plan
python bench.py --model /data/models/Qwen3-0.6B
```

当前压测参数按 vLLM 0.10.2 实现。优先复用服务器上兼容的环境和已有模型。RTX 4090 的数据单独建立基线，结果可把 `runs/` 同步回本机 D 盘。服务器模型路径通过命令行指定。

本项目的 4090 实验目录为 `~/experiments/inference-optimization-agent`，其中 `.venv/` 存放依赖，`models/` 存放模型，`runs/` 存放实验数据。服务器已有 Qwen3-8B BF16 权重和 tokenizer。需要恢复模型时，可在实验目录运行 `python3 fetch_qwen3_8b.py models/Qwen3-8B`，脚本会从 Qwen 的 ModelScope 仓库下载并校验 SHA-256。运行压测的命令如下。

```bash
source .venv/bin/activate
python bench.py --config smoke-4090.json
```

该配置将 vLLM 的显存预算设为 85%，上下文上限为 1024 token。实际可用的 KV cache 容量以启动日志为准。

## 用本机复现已有实验

在项目目录打开 PowerShell。纯逻辑测试无需 GPU 或第三方依赖。

```powershell
python -m unittest -v
wsl.exe -d RunHe
```

进入 WSL2 后执行以下命令。首次安装需要 uv 和数 GB 下载空间。已有环境可以从 source 行开始。

```bash
~/.local/bin/uv venv ~/.venvs/ioa --python /usr/bin/python3
~/.local/bin/uv pip install --python ~/.venvs/ioa/bin/python -r requirements.txt
source ~/.venvs/ioa/bin/activate
python bench.py --plan
python bench.py
```

配置文件 [smoke.json](smoke.json) 指向 D 盘上的本地 Qwen3-0.6B。可用 `--model` 指定另一份本地模型。WSL 的虚拟磁盘位于 `D:\WSL\RunHe`，现有虚拟环境、uv 缓存与 Linux 临时目录也落在 D 盘。本机的模型目录为 `D:\.cache\ioa\Qwen3-0.6B`，记录和日志保存在工作区的 `runs/`。在 Windows 侧用 `Get-PSDrive D` 检查物理可用空间，WSL 虚拟文件系统的可用空间可能远大于 D 盘实际剩余空间。

默认使用单卡、eager 执行、关闭前缀缓存，服务只绑定 127.0.0.1。以固定 seed 生成 16 个请求并保存到 `workload.jsonl`，预热和正式轮次都读取该文件。默认目标输入 128 token，输出 32 token，并发上限 2。压测用 ignore-eos 固定输出长度。可用 `--input-len 512` 和 `--concurrency 1` 测试不同负载。启动前请保证显存充足，减少其他 GPU 任务。

## 如何读结果

每次启动创建独立的 runs/UTC时间 目录。manifest.json 保存环境、参数、负载 SHA-256 与分词后的输入长度，server.log 记录启动信息。warmup 为预热，run-1 到 run-3 为测量轮次，分别保留官方 JSON、客户端日志和每 500 ms 的整卡采样 CSV。采样包含客户端启动时间和其他进程的占用，新增频率、温度、功耗和 P-state。median.json 记录各轮指标的中位数。任一轮未完成、实际长度不符或指标异常时，脚本报错并保留原始记录。

- TTFT 是从请求发出到首个 token 的等待时间。
- TPOT 是首个 token 之后平均每个输出 token 的耗时。
- E2EL 是一次请求的端到端耗时。
- request_throughput 和 output_throughput 分别以请求/秒和输出 token/秒计。

用 `python compare.py runs/基线目录 runs/修改后目录` 比较。变化率为 (修改后 / 基线 − 1) × 100%。延迟下降、吞吐上升通常更好。版本和模型内容需另行核对。16 个请求只够检查流程，P99 接近最大值，不能据此宣称性能提升。正式实验需要增加样本量、观察波动并验证输出正确性。

## 计划

| 时间 | 验收目标 | 状态 |
|---|---|---|
| 2026-12-15 | A/B：本地小模型、4090 基线与容器/worktree 隔离、工具调用和轨迹 | 完成 |
| 2026-12-21 | C：四级验证、独立评测层与可配置判定规则 | 完成 |
| 2026-12-25 | F：真实 vLLM 补丁、多负载报告与统一验收闭环 | 已冻结 |
| 2026-12-25 | D：四个可执行 Skills（Benchmark Result Interpretation → Correctness Regression → GPU Profiling Analysis → Inference Bottleneck Diagnosis） | 完成 |
| 2026-12-25 | E：经验检索与 Skills A/B 对照实验 | 完成（描述性结论） |
| 后续 | 简历与面试案例按真实实验结果陈述；可选经验迁移实验 | 未开始 |

每阶段保留失败记录。Phase A 期间可以结合测量阅读调度代码，源码修改留在 Phase F。

## 2026-12-14 首次 GPU 实测

WSL2 Ubuntu 22.04，RTX 4060 Laptop 8 GB，vLLM 0.10.2，Qwen3-0.6B。完整依赖见 requirements-wsl.lock，复现时可替代 requirements.txt。原始数据保留在本机 runs/20261214T074521070114Z。

| 轮次 | 输出 token/s | P95 TTFT ms | P95 TPOT ms | P95 E2EL ms |
|---|---:|---:|---:|---:|
| 1 | 63.47 | 69.21 | 33.49 | 1088.83 |
| 2 | 62.60 | 84.16 | 35.27 | 1174.23 |
| 3 | 63.57 | 63.31 | 32.62 | 1060.58 |

每轮完成 16/16，实测总输入 2028 token，目标总输入 2048，输出 512。后续比较检查总输入一致，尚未核对逐请求 token 序列。已用本次数据自比较，11 项差异均为零。尚无补丁收益或正确性结论。

两批同配置历史数据的吞吐量中位数分别为 63.47 和 111.56 token/s，差异为 75.77%。当时只采集显存和利用率，无法确认波动原因。两批退出都出现了 NCCL 进程组清理警告，服务正常释放端口。这些实验运行在本机 WSL，后续主要使用 RTX 4090 服务器。

2026-12-15 增加了固定负载和 GPU 遥测。已在本地验证相同配置两次生成同一个负载 SHA-256，6 项逻辑测试通过。本地推理在模型加载时停止，后续在 RTX 4090 服务器上建立新版基线。

## 2026-12-15 RTX 4090 上的 Qwen3-8B 冒烟测试

vLLM 0.10.2 使用 BF16 权重，日志记录模型占用 15.27 GiB，KV cache 可用 3.30 GiB。预热后的三轮各完成 16 个请求，输出吞吐量分别为 99.53、99.49、99.43 token/s。每轮 P95 TTFT 的中位数为 49.49 ms，每轮 P95 端到端延迟的中位数为 645.71 ms。完整数据已同步到本机 D 盘的 `runs/20261215T032956451810Z`。本次只覆盖一个小负载，用于确认 8B 能跑通。

## 4090 初版多负载基线

每批预热一轮，再正式测量三轮，每轮 16 个请求，各生成 32 个 token。输入长度为目标值。表中指标按三个正式轮次取中位数。

| 目标输入 token | 并发 | 输出 token/s | P95 TTFT ms | P95 TPOT ms | P95 E2EL ms | 结果目录 |
|---:|---:|---:|---:|---:|---:|---|
| 128 | 2 | 99.49 | 49.49 | 19.44 | 645.71 | `runs/20261215T032956451810Z` |
| 128 | 1 | 54.27 | 30.33 | 18.11 | 591.11 | `runs/20261215T033305505710Z` |
| 512 | 2 | 89.01 | 122.14 | 20.84 | 722.18 | `runs/20261215T033428716270Z` |
| 128 | 2 | 99.28 | 49.68 | 19.46 | 646.45 | `runs/20261215T033605910722Z` |

用 `compare.py` 对比两批 128 token、并发 2 的结果，固定负载哈希和配置一致，吞吐差异 −0.21%，P95 TTFT 差异 +0.37%。P99 的正式评估需要扩大单轮请求数。服务器已确认 Docker daemon 可访问，Nsight Systems 命令可运行。Phase B 的第一项验证是在隔离环境中调用一次基准测试并保存执行轨迹。

## Phase B 容器压测

在 4090 服务器的实验目录运行以下命令。运行器使用服务器已有的 `python:3.10-slim` 镜像和 Python 3.10 实验依赖。运行日志保存解析后的镜像 ID。

```bash
python3 agent_runtime.py \
  --model-dir models/Qwen3-8B \
  --site-packages .venv/lib/python3.10/site-packages
```

容器只能看到指定 GPU，使用无外网的独立网络、只读根文件系统及只读模型、脚本和依赖挂载。每次执行单独写入 `agent-runs/<任务ID>/`。其中 `trace.jsonl` 记录 Task、Plan、Baseline 和 Report 事件，`benchmark.log` 保存命令输出，`artifacts/` 保存原始压测结果。

2026-12-15 在真实 4090 上验证成功。容器内测量三轮，各完成 16 个请求，吞吐中位数 99.25 token/s，P95 TTFT 49.69 ms。强制使用 1 秒超时的验证记录了 `timed_out`，Docker 随后没有残留该任务容器。这个流程验证了固定的 `run_benchmark` 调用。

## Phase B 源码检索

`source_tools.py` 使用 Git Worktree 将任务固定在明确的提交上。它记录 Worktree 创建或复用、文字检索、指定行读取和 Git diff，每个工具的输入、耗时及结果都保存在 `agent-runs/<任务ID>/`。已有 Worktree 使用 `--reuse-worktree`，复用前会检查它的 Git 仓库和当前提交。

本机已检出 vLLM v0.10.2，仓库对象保存在 D 盘，Codex 关联的 Worktree 位于 `C:\Users\18356\.codex\worktrees\ioa-v0102\vllm`。已在该 Worktree 中检索调度函数并读取 `vllm/v1/core/sched/scheduler.py` 的实现，初始 Git diff 为空。下一步是将基于该 Worktree 的测试执行接入隔离流程。

每批 GPU 基线、容器失败记录和源码检索轨迹见 [实验索引](experiments/README.md)。

## Phase B 容器调度器测试

`scheduler_tests.py` 从固定提交的 Git 归档导入 vLLM Python 源码，沿用同版本 wheel 的预编译扩展。服务器的 `cache/test-fixtures/` 保存 OPT-125M 和 LLaVA 的配置与 tokenizer。测试使用这些配置构造请求和模拟输出。Qwen3-8B 继续用于真实推理压测。

在 4090 服务器的实验目录运行：

```bash
python3 scheduler_tests.py \
  --source-archive cache/source/scheduler-source.tar.gz \
  --site-packages .venv/lib/python3.10/site-packages \
  --fixture-cache cache/test-fixtures \
  --suite core
```

冒烟组选取的 17 个用例全部通过。完整组运行上游 `test_scheduler.py` 和 `test_async_scheduler.py`，46 个用例全部通过，pytest 耗时 25.06 秒，另记录了 4 条 Triton 弃用警告。测试依赖使用清华源下载的离线 wheel，版本见 [requirements-test.txt](requirements-test.txt)。后续补丁的验收还需要对应的正确性检查与 Qwen3-8B 独立性能数据。

## Phase B 工具注册与任务状态机

`agent/` 包把既有工具统一交给注册中心调度：`tool_schema.py` 定义严格输入契约，`tool_registry.py` 注册 8 个工具（输入校验、轨迹事件、JSON 产物、结构化失败，GPU 工具在非 Linux 主机拒绝），`state_machine.py` 实现 13 状态任务状态机（迭代受 `max_iterations` 限制），`safety_guard.py` 把验收约束全部配置化（测试失败禁止性能验收、正确性失败禁止接受、超容差回滚、接受必须通过正确性），`orchestrator.py` 按 JSON 计划串联 prelude 与多轮 attempt 并记录每步决策。实现与结论见 [Agent 验证](experiments/agent/RESULTS.md)。

本机运行（含 46 项单元测试，其中 31 项为本阶段新增）：

```powershell
python -m unittest -v
python -m agent.orchestrator --plan experiments/agent/rerun-consistency.json --task-id tool-registry-fsm-01
```

4090 服务器运行（`agent/` 与计划文件需先同步到实验目录）：

```bash
python3 -m unittest
python3 -m agent.orchestrator --plan experiments/agent/scheduler-tests-4090.json --task-id tool-registry-fsm-02
python3 -m agent.orchestrator --plan experiments/agent/rerun-consistency-4090.json --task-id tool-registry-fsm-03
```

三次集成均使用真实工具与真实数据：本机在 vLLM v0.10.2 固定 worktree 完成源码实检并对比两批 4090 基线；服务器经注册中心在容器内跑完调度器 46 项测试（全部通过），并就地复现了同样的基线对比。同配置复跑的 p50 TTFT 中位数差异 −1.38%，超过默认 1% 回滚容差，守卫判回滚——在用于真实补丁验收前需按指标校准容差。三份轨迹归档为 `records-2026-12-15-agent.zip`。

## Phase B-4 验收机制校准与 GPU 集成

A/A 稳定性实验（无代码修改）：四种负载配置（输入 128/512 × 并发 1/2）各 12 次独立重复，共 48 个有效轮次。结论：吞吐噪声 ≤0.31%（1% 容差可靠）；并发下 p50 TTFT 因分位数量化噪声高达 ±20%，不可作验收主据；p95/p99 的容差按最坏复跑波动加余量确定。校准后的分指标容差已写入 `AcceptancePolicy` 默认值，判定规则：ACCEPT 需充分性能证据且通过正确性，ROLLBACK 针对明确退化或正确性失败，ITERATE 表示未达目标，INCONCLUSIVE 表示证据不足。`bench.py` 同时修复了上一轮服务退出拖尾导致的端口冲突（等待最多 60 秒）。

验收机制增强：多轮迭代间清空候选证据（Test/Correctness/Benchmark/Evaluate）只保留全局证据；`AcceptancePolicy(strict=True)` 拒绝缺少单元测试或正确性证据的验收；`regression_tolerances` 支持按指标覆盖。

经注册中心完成四项 GPU 集成：容器化基准（99.28 token/s，落在基线区间）、正确性双次串行采集与严格对比（0 差异）、Nsight Systems 采集（轨迹 + SQLite）、1 秒超时路径（`timed_out` 且无残留容器）。全部结论与原始数据见 [Agent 验证](experiments/agent/RESULTS.md)，轨迹归档 `records-2026-12-15-aa-integration.zip`。

A/A 实验运行方式（服务器实验目录，脚本 `experiments/agent/aa_stability.sh`，补跑 `aa_resume.sh`，分析 `analyze_aa.py`）：

```bash
nohup bash experiments/agent/aa_stability.sh > aa-stability.log 2>&1 &
PYTHONPATH=. python3 experiments/agent/analyze_aa.py runs 20261215T0735 experiments/agent/aa-analysis.json
```

## Phase B-5 经验存储与检索

`agent/memory/` 实现 SQLite 经验库:四张表(主体/指标/证据/标签)、严格记录校验、content_hash 去重、事务写入与回滚。`save_experience` 和 `search_experience` 已注册进 Tool Registry(现共 11 个工具)。12 条种子经验(EXP-001~012)从既有真实实验导入,证据文件以 SHA-256 关联,缺失证据降级为 observed;历史观察不自动升级为已验证结论,重复导入零新增。

编排器接入:每轮 Evaluate 判定后保存一条经验(ACCEPT/ROLLBACK/ITERATE/INCONCLUSIVE 均保存,blocked/failed 任务保存故障记录),任务开始前按 `memory.query` 检索历史经验,`exclude_current_task` 防止任务引用自身未完成记录;写库失败只记录决策、不改变任务判定。`memory` 开关(enabled/retrieve/save/top_k/exclude_current_task)为 Phase E 消融实验预留。

20 条查询评测集(14 条相关 + 6 条负例):Hit@1、Hit@3、MRR 均为 1.0,负例全部正确返回空,超过 0.8/0.9/0.85 的验收目标(小规模人工查询集,泛化评估留待 Phase E)。导入与评测命令:

```powershell
python -m agent.memory.importer
python -m agent.memory.evaluate --db data/memory/experiences.sqlite3 --queries experiments/agent/memory-queries.json --output experiments/agent/memory-eval.json
```

数据库位于 `data/`(gitignored),结构与种子导入器纳入版本管理;双端数据库快照与评测记录归档为 `records-2026-12-15-memory.zip`。结论见 [Agent 验证](experiments/agent/RESULTS.md)。

## Phase B-6 LLM 接入与自主决策

决策模型经 OpenAI 兼容接口接入(当前 DeepSeek),与 4090 上的被测模型分离:本机负责编排与决策,`agent/execution/` 把 GPU 工具经 SSH 委托给服务器上的固定幂等 worker(call_id 防重复提交),LLM 只命名工具、从不生成 shell 命令。结构化决策协议(六类动作)由确定性程序裁决:阈值、迭代上限、预算与最终 ACCEPT 判定都不由模型决定。`agent/controller.py` 实现逐步决策循环:检索经验 → 构建紧凑上下文(状态/合法转移/工具 schema/证据摘要/拒绝原因)→ 调用 LLM → 校验 → 执行 → 观察回传;无效决策与工具失败作为观察反馈,预算(LLM 调用/工具调用/基准次数/输入 token/墙钟)耗尽即停止并如实报告。

首次真实 LLM 实验 B6-02(DeepSeek,只读工具):16 次决策内自主检索经验、分页读取实验文档、产出引用真实行号与数字的 P50 TTFT 波动分析与验收建议,引用经核实与原文一致;三次未完成尝试连同失败原因一并归档。完整命令:

```powershell
$env:LLM_API_KEY = "<your key>"
python -m agent.controller --task "@experiments/agent/b6-02-task.txt" --task-id b6-02-analysis-05 `
  --llm-config "experiments/agent/llm-deepseek.json" --tools "search_experience,read_experiment,compare_experiments" `
  --budget "experiments/agent/b6-02-budget.json" --memory-config "experiments/agent/b6-02-memory.json"
```

结论与记录见 [Agent 验证](experiments/agent/RESULTS.md),轨迹归档 `records-2026-12-15-b6-02.zip`。

### B6-03/B6-04:自主 GPU 实验

B6-03(DeepSeek Pro,程序化验收 100/100):Agent 仅凭自然语言任务自主选择配置、经 SSH worker 执行真实 GPU 基准(99.58 tok/s)、引用历史区间判定偏差 +0.30% 在容差内、并将 p50 TTFT 排除出验收依据;打分器 `experiments/agent/score_b6_03.py` 用真实产物核对每项得分,虚构数据一票否决。B6-04(A 输入不匹配/B 并发不匹配/C 候选 run 不存在):三种异常下 Agent 均拒绝编造、如实报告证据不足并给出可操作的后续建议;D/E 由故障注入单测覆盖。中间两次诚实失败(模型拒绝在没有测量数字时编造)推动了 `run_benchmark` 返回 median 指标的修复;归档 `records-2026-12-16-b6-03-04.zip`。

### B6-05:Flash 模型对照

`experiments/agent/run_b6_05.py` 批量驱动三个任务(历史分析/GPU 基线复现/异常纠错)各 3 次 Flash 重复:9/9 finished,GPU 基线 3 次全部程序化验收 100 分、0 非法决策,纠错任务全部明确引用工具拒绝原因并拒绝编造。合计 60.4 万输入 token、46.5 分钟。与 Pro 单样本(100 分)质量持平,输出 token 约为其 1/3——本轮任务域内 Flash 为默认决策模型。汇总见 `experiments/agent/b6-05-flash-results.json`,归档 `records-2026-12-16-b6-05.zip`。Phase B-6 闭环完成,进入 Phase C 评测体系。

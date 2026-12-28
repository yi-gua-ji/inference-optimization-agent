# Inference Optimization Agent

面向 vLLM 的自动化推理优化研发 Agent：在隔离环境中阅读真实源码、提出并实施最小化 Patch，用独立正确性测试、微基准与多负载端到端实验验证收益，并由统一验收引擎给出可复现的判定。

- 目标引擎：vLLM 0.10.2（提交 `01efc7ef781391e744ed08c3292817a773d654e6`）
- 被测模型：Qwen3-8B BF16（RTX 4090）
- 编排语言：Python；任务/实验/轨迹：SQLite + JSONL
- 已完成两个真实源码 Patch（C1、D1），均保留完整 Diff 与诚实的失败/不接受判定

<p align="left"><img src="experiments/figures/project_overview.png" width="760" alt="D1 local gain and end-to-end tradeoff"></p>
<p align="left"><img src="experiments/figures/g02_results.png" width="760" alt="G-02 180-run factorial results"></p>

## 核心能力

| 模块 | 说明 |
|---|---|
| Benchmark Engine | 固定种子负载、`vllm serve` + `vllm bench serve`、TTFT/TPOT/E2EL P50/P95/P99、吞吐与 GPU 遥测 |
| Agent Runtime | 13 状态机、Tool Registry（15 个工具）、任务轨迹、SQLite 经验库与加权检索、LLM 结构化决策 |
| 四级验收 | L1 构建与上游测试 → L2 Golden + 100 条模型输出 → L3 CPU8 串行微基准 → L4 24 臂 GPU E2E；统一 `AcceptanceEngine` |
| 源码身份绑定 | 候选 Worktree + 文件 SHA-256 + 服务进程探针，拒绝无身份的性能结果 |
| Profiling V2 | Fresh Prefill / Decode / Mixed 三场景，只对 `schedule()` 启用 cProfile，热点排序与正式测量分离 |
| 可执行 Skills | Benchmark Result Interpretation、Correctness Regression、GPU Profiling Analysis、Inference Bottleneck Diagnosis |
| 正式评测运行器 | 2×2 因子四臂、冻结 manifest + 逐文件源码清单、实验条件审计、不可变账本与断点恢复 |

## 目录结构

```text
ioa/                   核心 CLI 模块（压测、比较、正确性、源码工具、容器执行）
configs/               压测配置 JSON
agent/                 状态机、工具注册、控制器、执行层、经验库与 LLM 客户端
evaluation/            统一验收引擎、冻结策略、证据契约、评测器与分类指标
microbench/            调度器微基准、场景/预设、Profiling V2
skills/                Phase D 四个可执行 Skill（SKILL.md + run_skill.py + Schema + 测试）
campaigns/             正式验收驱动与判定构建器
experiments/           实验文档、索引、校准数据与结果报告（figures/ 含总览图与生成脚本）
acceptance-runs/       各候选的原始验收证据与版本化 verdict
experiments/agent/run_g02.py  正式 180 次实验运行器
```

原始压测与轨迹位于 `runs/`、`agent-runs/`、`acceptance-runs/`（已 gitignore）；关键结论与 SHA-256 归档保存在 `archives/`。

## 快速开始

所有正式实验与测试在 `ssh chunge` 的 `~/experiments/inference-optimization-agent` 上执行；Windows 侧仅用于编辑、同步与 git 提交。

```bash
# 纯逻辑测试，无需 GPU
python3 -m unittest discover -q

# 查看压测命令与参数（不实际启动服务）
source .venv/bin/activate
python -m ioa.bench --plan

# 4090 单配置压测
python -m ioa.bench --config configs/smoke-4090.json

# 固定提交的 vLLM 上游调度器测试（46 项）
python3 -m ioa.scheduler_tests \
  --source-archive cache/source/scheduler-source.tar.gz \
  --site-packages .venv/lib/python3.10/site-packages \
  --fixture-cache cache/test-fixtures --suite core

# 离线体验一键 Demo（无需 GPU / API Key，回放真实 G-02 轨迹）
python -m ioa.demo --mode replay
python -m ioa.demo --mode mock       # Mock Agent 完整流程
python -m ioa.demo --mode live       # 真实 GPU + LLM API（需密钥与容器）

# 只读检查 G-02 正式实验记录（历史冻结身份见 docs/REPRODUCIBILITY.md）
python3 -c "import json;d=json.load(open('agent-runs/g02-real/G02_RESULTS.json'));print(d['status'],d['completion_gate'])"
```

依赖见 `requirements.txt`、`requirements-test.txt`、`requirements-wsl.lock` 与 `pyproject.toml`；Docker 部署见 [docs/DOCKER.md](docs/DOCKER.md)。

## 关键结果摘要

| 阶段 | 结论 | 详细记录 |
|---|---|---|
| 串行注入校准 | spin 0/7/37/111µs 在 S4 上 −1.406% / −1.524% / −5.483% / −16.233%，后两档正确判回归 | [校准数据](experiments/microbenchmark/c4-07-serial-calibration.json) |
| noop 正式验收 | `INCONCLUSIVE / NO_E2E_GAIN`，全 6 级证据消费 | [REPORT](acceptance-runs/c4-07-noop-formal-v1/REPORT.md) |
| C1 Patch | `kv_cache_coordinator` 单 group 快速路径；L3 污染判 `INCONCLUSIVE / STALE_OR_INVALID_EVIDENCE` | [Diff](acceptance-runs/c4-08-patch001/c1-coordinator-fastpath.diff) · [verdict](acceptance-runs/c4-08-patch001-l4/verdict.json) |
| D1 Patch（版本化复评） | 增量 KV 块 ID；S7-D 局部 +5.925% 确认收益，E2 吞吐 −1.133% 软退化，无 ≥5% E2E 收益 → `PERFORMANCE_TRADEOFF / SOFT_REGRESSION` | [Phase F 结果](experiments/phase-f/RESULTS.md) · [策略差异](acceptance-runs/c4-08-patch002-l4/v2-frozen-20261224/POLICY_VERSION_DIFF.md) |
| S7-D / S8-M 校准 | 10 对 A/A 独立确认，噪声带 4.266% / 3.175%，已注册进冻结策略 | [确认结果](acceptance-runs/c4-08-patch002/calibration-s7-s8/CONFIRM_RESULTS.md) |
| C-6 / Phase E v1–v4 | 因 Memory ON 检索跳过、Memory OFF 仍访问经验库，**降级为开发实验，不作正式 A/B 结论** | [PHASE_E_RESULTS](experiments/agent/PHASE_E_RESULTS.md) |
| Phase G-01 / G-01.5 / G-01.6 | 四臂条件审计、冻结 manifest 与逐文件源码清单；180 次 Mock 演练与四项故障模拟通过；chunge 369 项测试 OK | [G-01 预检](experiments/agent/PHASE_G_PILOT_REPORT.md) · [G-01.6 报告](experiments/agent/PHASE_G016_REPORT.md) |
| Phase G-02（正式 180 次） | 180/180 有效、严格配对与版本检查 clean；base 48.89% → memory_only 75.56% / skills_only 60.00% / full 75.56%（描述性，开发集） | [G-02 结果](experiments/agent/PHASE_G02_RESULTS.md) |

## 文档索引

- [项目任务书](项目书.md)：阶段清单与真实完成状态
- [实验索引](experiments/README.md)：全部实验入口与归档
- [Phase F 冻结结果](experiments/phase-f/RESULTS.md)：真实源码 Patch 与四级验收
- [Phase D Skills](skills/README.md)：四个可执行 Skill
- [Phase G-01.6 报告](experiments/agent/PHASE_G016_REPORT.md)：G-02 正式运行器就绪状态、预算与交付命令
- [Phase G-02 结果](experiments/agent/PHASE_G02_RESULTS.md)：180 次正式实验结果与资源账本
- [换机恢复手册](docs/BOOTSTRAP.md) · [技术报告](docs/TECHNICAL_REPORT.md) · [三版简历描述](docs/RESUME_VARIANTS.md) · [面试讲解](docs/INTERVIEW_PREP.md) · [可复现性检查](docs/REPRODUCIBILITY.md) · [Docker 部署](docs/DOCKER.md)

## 当前状态与边界

Phase A–F、Phase D 与 Phase G-02 正式 180 次 DeepSeek Flash 实验均已完成并冻结；严格配对、版本身份与条件审计全部通过。已有 15 个任务经过多轮开发调试，属于开发集，配对差异仅作描述性结论；真正未参与调试的保留集（G-03）为后续独立泛化评测。G-02 冻结源码清单对应提交 `4758bb7`，交付阶段新增的 `ioa/demo.py` 不改动 G-02 历史身份，详见 [可复现性检查](docs/REPRODUCIBILITY.md)。

实验纪律：固定种子与冻结负载哈希；所有结果记录原始数据、执行命令、源码身份、环境信息与 SHA-256；CPU 微基准与 GPU 压测互斥；正确性先于性能；不虚构 GPU/API 结果，不把启动参数或并发调整描述为源码优化。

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

## 未解决问题

- GPU 四工具(`run_benchmark`、`run_correctness` 采集、`run_profiler`)尚未经注册中心在真实 GPU 任务中调用;`run_correctness` 目前只注册了对比端,采集端仍走独立脚本。
- 迭代上限测试在 stub 计划上验证;真实"提出新假设"的迭代需要接入大模型(Step 4)。
- 经验存储与检索(Step 3)未开始。

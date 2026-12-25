# C-6 / Phase E 开发实验（v4，已降级，不作正式 A/B 结论）

> **有效性声明（Phase G-01，2026-12-25）**：Codex 只读审阅提交 `374746a` 并核查 chunge 上全部 45 次 v4 轨迹后，确认两个 P0 实验有效性问题：① Memory ON 两臂 15/15 均出现 `memory_retrieval_skipped`，自动检索从未执行；② Memory OFF 基线臂有 6 个任务调用 `search_experience`。因此**下文 v4 的成功率差异（9 → 10 → 11）不构成 Memory 或 Skills 提升成功率的证据**，应视为开发实验与负面记录。正式评测已移入 Phase G（四臂 2×2 因子设计 + 运行后条件审计 + 冻结只读经验快照），所有 v1–v4 原始记录保留不删。

完成日期：2026-12-25。所有执行、评分与归档均在 `ssh chunge` 的 `~/experiments/inference-optimization-agent` 上实测，决策模型 `deepseek-flash`（配置 `experiments/agent/llm-deepseek-flash.json`），API key 仅存于 `~/.ioa_llm_key`（chmod 600，未入仓库）。15 个冻结任务来自 `evaluation/tasks.json`（10 dev + 5 held_out），每臂每任务一次独立运行，逐任务由独立 oracle `evaluation.evaluators.evaluate_task_run()` 评分，原始轨迹与 `evaluation.json` 保存在 `agent-runs/c6-eval/`。

## 1. 最终对照（v4，同批同配置配对）

| 臂 | 经验检索 | Skills | 通过 | 通过率 | 均分 | 平均 LLM 调用 | 平均工具调用 | 平均输入 token | 平均墙钟 s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `c6-flash-base-v4` | off | none | 9/15 | 60.00% | 89.67 | 7.53 | 5.33 | 27022.20 | 42.85 |
| `phase-e-memory-on-v4` | on | none | 10/15 | 66.67% | 91.47 | 8.47 | 6.40 | 32512.00 | 60.17 |
| `phase-e-skills-on-v4` | on | context | 11/15 | 73.33% | 91.87 | 7.07 | 5.53 | 40677.13 | 40.47 |

与 C-6 基线的逐任务配对差异：

| 臂 | 净得 | 净失 | 均分 Δ | 配对中位数 Δ [bootstrap CI95] | Δ LLM 调用 | Δ 输入 token |
|---|---|---|---:|---|---:|---:|
| `phase-e-memory-on-v4` | T12 | — | +1.80 | 0 [0, 0] | +0.93 | +5489.80 |
| `phase-e-skills-on-v4` | T02、T12 | — | +2.20 | 0 [0, 0] | −0.47 | +13654.93 |

~~结论：在 15 个冻结任务上，开启经验检索与注入 Phase D Skills 上下文带来单调提升且零回归（9 → 10 → 11 通过）……~~ **该结论已作废（Phase G-01 P0-1/P0-2）**：Memory ON 自动检索全部跳过、Memory OFF 基线仍能读取经验库，上述差异由实验条件违规造成，不可解释为 Memory/Skills 的效果。保留原文仅作历史失败记录；有效结论以 Phase G 四臂审计通过的实验为准。

## 2. 剩余失败与边界

- 三臂均未通过的 4 题：`T05`（漏引 `vllm/v1/core/sched/output.py`）、`T07`/`T08`（严格字面判据：`WITHIN_TOLERANCE` 大小写、冻结历史参考值、1.0% 容差）、`T09`（证据引用可追溯性）。这些是 Agent 输出精度问题，不是评测器崩溃；评测器未为提升通过率而放宽任何判据。
- 全流程 `python3 -m unittest discover -q` → `Ran 304 tests, OK (skipped=3)`。

## 3. 脚手架迭代记录（诚实保留 v1–v3 失败现场）

| 版本 | 发现的问题 | 处理 |
|---|---|---|
| v1 | 未给真实 worktree/config/fixture 输入；T07 `measured` 为浮点数导致 `evaluate_baseline_report` 抛异常中断 | 保留原始记录，标脚手架不完整；v2 补真实路径与严格 `format_failure` 兜底 |
| v2 | `/tmp/micro-src` 无 `.git` 导致 source 工具全拒；512 配置缺 `port`；`run_tests` 缺归档/夹具路径；T12 允许列表漏 `get_remote_job_status` | 保留记录；v3 为固定源码建本地 git 索引（内容与 `cache/source/scheduler-source.tar.gz` 一致）、新建带端口的可运行 512 配置、补齐路径与工具 |
| v3 | Tool Registry 产物格式（`median_metrics` 顶层、无 `duration_seconds`）与评测器旧 SSH 格式不符；`evidence_refs` 引用了不接受的 `artifacts/...` | 评测器兼容双产物格式并离线重评 45 个真实运行（保留 `evaluation-before-rescore.json`）；v4 补 `duration_seconds` 与证据根路径提示 |
| v4 | 无脚手架崩溃；剩余失败均为 Agent 字面精度问题 | 定为最终可比值 |

## 4. 复现命令（chunge）

```bash
source .venv/bin/activate
bash experiments/agent/run_c6_evaluation.sh
python3 experiments/agent/compare_c6_arms.py
```

原始汇总：`agent-runs/c6-eval/PHASE_E_COMPARISON.json` 与 `agent-runs/c6-eval/PHASE_E_COMPARISON.md`；事件日志 `agent-runs/c6-eval/events.jsonl`。归档 `archives/records-2026-12-25-phase-e.zip`（同名 `.sha256`）。

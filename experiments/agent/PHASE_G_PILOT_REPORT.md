# Phase G-01 Commit 5：DeepSeek Flash 16 次实弹预检报告

日期：2026-12-25。执行环境：`ssh chunge` 的 `~/experiments/inference-optimization-agent`，决策模型 `deepseek-flash`，API key 仅存 `~/.ioa_llm_key`（chmod 600）。预检范围：`T02, T03, T07, T12` × 四臂 × 1 次 = **16 次真实 Agent 运行**；严格**未启动** G-02 的 180 次正式实验。

## 1. 四臂条件与真实 trace 证据

| 臂 | Memory | Skills | 运行数 | 条件审计 VALID | INVALID_EXPERIMENT | `search_experience` 事件 | `memory_retrieval*` 决策 | `memory_context_injected` | 命中进入上下文 | Skills 注入证明 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | OFF | OFF | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0/4 |
| `memory_only` | ON | OFF | 4 | 4 | 0 | 4 | 4 | 4 | 4/4 | 0/4 |
| `skills_only` | OFF | ON | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 4/4 |
| `full` | ON | ON | 4 | 4 | 0 | 4 | 4 | 4 | 4/4 | 4/4 |

证据位置（每臂每任务独立目录 `agent-runs/phase-g-pilot-v2/<arm>/<task_id>/r01/`）：
- Memory OFF：`trace.jsonl` 中零 `search_experience` / `save_experience` / `memory_retrieval*` / `memory_context_injected`，且 `task.txt` 无 Skills 标记；`memory_retrieval_audit.json` 状态 `memory_off`。
- Memory ON：`trace.jsonl` 含一次 `memory_retrieval` 决策 + 一次 `search_experience` tool_started/succeeded（只读冻结快照 `data/memory/snapshots/experiences-8a843d1a2872.sqlite3`，SHA-256 `8a843d1a2872…`），`memory_context_injected` 记录 `experience_ids`、`context_sha256`、`contains_hit_ids=true`；`memory_retrieval_audit.json` 含 `query`（来自公开任务字段）、`query_sha256`、`db_sha256`、命中列表与耗时。
- Skills ON：`skills_injection_proof.json` 与 `task.txt` 中 `PHASE_G_SKILLS_INJECTION_PROOF` 标记，SHA-256 `fdfdb25c7cf93fcd5a4a24324f9e34e36383834045eda19c1d4b942408887af2`，四个 Skill 名称齐全；Skills OFF 臂均为 0。
- 四臂无交叉污染：各臂独立目录、冻结只读经验快照未被写入（SHA-256 前后一致）、`compare_c6_arms.py --task-ids T02,T03,T07,T12` 严格配对通过（0 重复、0 缺失、0 跨版本污染）。

## 2. 预检结果（描述性，n=4 任务/臂，不作结论性 A/B 判定）

| 臂 | 通过 | 通过率 | raw_score 均值 | veto_triggered | 逐任务（eval/score） |
|---|---:|---:|---:|---:|---|
| `base` | 2/4 | 50.00% | 86.25 | 1 | T02 failed/60, T03 passed/100, T07 passed/85, T12 passed/100 |
| `memory_only` | 3/4 | 75.00% | 100.00 | 1 | T02 passed/100, T03 passed/100, T07 failed/100(veto), T12 passed/100 |
| `skills_only` | 1/4 | 25.00% | 84.50 | 1 | T02 failed/80, T03 passed/100, T07 failed/75, T12 failed/83 |
| `full` | 2/4 | 50.00% | 93.25 | 1 | T02 passed/100, T03 passed/100, T07 failed/75, T12 failed/75 |

注意：`memory_only/T07` 出现 `raw_score=100` 但 `evaluation_status=failed`（严格否决触发），已由 Commit 3 的 `raw_score`/`veto_triggered`/`veto_reasons` 分离如实呈现，未放宽判据。四臂仅 4 题、各 1 次重复，差异不构成统计结论；本预检目的仅为验证实验条件、审计器、上下文注入与评测器链路可用。

## 3. 预检中发现并修复的两处问题

1. **Memory ON 重复检索导致 `INVALID_EXPERIMENT`**：首轮 pilot（`agent-runs/phase-g-pilot/`，保留）中 `memory_only/T03` 因 LLM 额外调用 `search_experience` 2 次，累计 3 次检索，被审计器正确标为 `INVALID_EXPERIMENT`（`memory_on_expected_one_real_search_experience_got_3`）。修复：Memory ON 工具白名单也移除 `search_experience`（自动检索通过 `orchestrator._retrieve_memory` 的 `_dispatch` 独立执行），保证单次受控检索；`phase_g_configs.json` 同步更新。
2. **比较器对声明子集报缺失单元格**：预检只跑 4 题，比较器按 15 题校验。新增 `--task-ids` 声明子集（仍对声明的每个 `(task_id, repeat)` 严格校验），`run_phase_g_pilot.sh` 传入 `T02,T03,T07,T12`。

## 4. 历史实验降级与后续

- v1–v4 C-6/Phase E 与首轮 pilot 均保留为开发/失败现场；v4 此前“Memory 提升成功率”的表述已作废，见 [PHASE_E_RESULTS.md](PHASE_E_RESULTS.md)。
- 服务器全量测试 `python3 -m unittest discover -q` → `Ran 327 tests, OK (skipped=3)`。
- 汇总文件：`agent-runs/phase-g-pilot-v2/PHASE_G_PILOT_COMPARISON.json` / `.md`、`events.jsonl`；归档 `archives/records-2026-12-25-phase-g01.zip`（同名 `.sha256`）。
- **后续 G-02（未启动）**：15 任务 × 4 臂 × 3 次重复 = 180 次 Agent 运行，固定随机种子与平衡顺序，记录 token、调用次数、缓存、实际费用、墙钟与成功率；并另建真正未参与调试的保留集。

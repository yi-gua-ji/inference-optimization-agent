# Phase G-01.5 Commit 4：180 次 MockClient 完整演练与正式实验资源估算

日期：2026-12-25。所有执行与测试均在 `ssh chunge` 的 `~/experiments/inference-optimization-agent` 完成。**仅 MockClient 演练，未启动 180 次真实 DeepSeek Flash API 实验**，等待 Codex 审阅正式运行器后再启动。

## 1. 180 次演练结果（真实落盘证据）

- Runner：`experiments/agent/run_g02.py --dry-run-mock --out-root agent-runs/g02-mock-rehearsal`
- 冻结 manifest：`experiments/agent/campaign_manifest.json`（SHA-256 `56d3ed622619c11010507b002a142a6b95f1f9e65f82e9a8dde58620923c628c`），`campaign_version=g02-frozen-20261225-v1`，`git_commit=5350e9e…`，`random_seed=20261225`，`repeats=3`，180 条 `task_order.json`（45 个 `(task_id, repeat)` 四臂配对块按固定种子平衡打乱）。
- 运行数：**180/180**（每臂 45 次、15 任务 × 3 重复；`repeat ∈ {1,2,3}`）。
- 身份绑定：180/180 `campaign_version=g02-frozen-20261225-v1`，四臂 `arm_config_sha256` 与冻结 manifest 逐一匹配（base `48ea46a0…`、memory_only `28d3a691…`、skills_only `19c61805…`、full `1a4361bb…`），180/180 `experiment_audit.valid=True`，0 `INVALID_EXPERIMENT`。
- 严格配对（来自 `G02_RESULTS.md`）：`strict_pairing=passed`，`duplicates=0`、`missing_cells=0`、`extra_cells=0`、`bad_records=0`、`path_mismatches=0`、`contamination=0`、`version_check=clean`。
- 费用：180/180 `actual_cost_usd=None`，`cost_unknown=true`，按规则报告 Token 与调用次数，不虚构费用；请求模型 `deepseek-flash`，返回模型含 `mock-model`（演练标记）。
- 反例测试：服务器 `python3 -m unittest discover -q` → `Ran 353 tests, OK (skipped=3)`，覆盖 `campaign_version=None`、`arm_config_sha256=None`、不同 commit 混入、Memory 快照变化、Skills 内容变化、`T07/r04` 额外重复、同任务重复覆盖、三次重复成本不同、中断续跑、已完成记录证据丢失、不同实验臂身份错配、缺失审计字段非 VALID、`INVALID_EXPERIMENT` 单独归档、task_id 聚类 paired bootstrap、Pass@3/Pass³/Cost per Successful Task、2×2 交互作用。

## 2. 180 次真实实验资源估算（依据 pilot-v2 的 16 次真实 Flash 轨迹）

估算基数为 Phase G-01 Commit 5 的 `agent-runs/phase-g-pilot-v2/`（条件审计 16/16 VALID，四臂真实 Flash 运行）：

| 指标 | pilot-v2 均值/次 | 180 次线性估算 | 说明 |
|---|---:|---:|---|
| 输入 token | 63,299 | ≈ 11.39M（按中位数 49,177 约 8.85M） | 含工具 schema 与经验上下文 |
| 输出 token | 13,625 | ≈ 2.45M | 结构化决策 JSON |
| LLM 调用 | 11.06 | ≈ 1,991 | 含有限重试 |
| 工具调用 | 9.31 | ≈ 1,676 | 含 1 次自动经验检索（Memory ON） |
| 墙钟时间 | ≈ 140.5 s/题（T02 192s、T03 63s、T07 259s、T12 48s） | ≈ 7.0 h（含 API 尖峰约 10–12 h） | 180 次按平衡块顺序串行 |

- **账户预算需求**：建议预留 ≥12M 输入 token + ≥3M 输出 token 的 DeepSeek Flash 额度，并留约 20% API 重试余量。实际美元费用**未知**（未配置价格表，禁止虚构），需按账户实时单价以 `input_tokens × 单价_in + output_tokens × 单价_out` 计算。
- **GPU/容器占用**：T07/T08 各 1 次 `run_benchmark` × 4 臂 × 3 重复 = 24 次 GPU 容器压测（每次约 2–3 min，约 48–72 min）；T09 `run_tests` × 4 × 3 = 12 次容器单元测试（每次约 40–60 s，约 8–12 min）。由同一把 `flock /tmp/weekend-gpu.lock` 串行，合计约 1–1.5 h GPU/容器时间，与 LLM 调用重叠时由锁保证互斥。
- **预算护栏**：`run_g02.py` 记录 token 与 `actual_cost=None`，不因未知费用静默记 0；如后续配置价格表，需在冻结 manifest 之外显式提供并重新冻结。

## 3. 启动条件与边界

- 本轮**不启动**真实 180 次 API 实验；启动需 Codex 审阅正式运行器后由负责人显式执行 `python3 experiments/agent/run_g02.py --execute-real-180 --resume`。
- 实验中途不改提示词、任务答案或评分器；冻结 manifest 的 SHA-256 集合作为唯一身份依据。
- 原始演练数据：`agent-runs/g02-mock-rehearsal/`（`G02_RESULTS.json` / `.md`、`task_order.json`、`state.json`、`heartbeat.json`、`events.jsonl`、180 份 `evaluation.json` 与完整 trace）；归档 `archives/records-2026-12-25-phase-g015.zip`（同名 `.sha256`）。

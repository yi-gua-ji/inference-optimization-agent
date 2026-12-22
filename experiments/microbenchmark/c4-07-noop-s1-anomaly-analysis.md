# noop L3 S1 +55.57% 异常:纯本地只读诊断

完整结构化证据见同目录 `c4-07-noop-s1-anomaly-analysis.json`。本次只读本地文件,未访问服务器、未跑任何 GPU/CPU 微基准、未修改 campaign 数据。

## 数据可得性(重要)

`REPORT.md` 指向的正式 campaign 目录 `experiments/microbenchmark/campaigns/c4-07-noop-20261218-164640` **在本地不存在**:Glob、campaigns 目录枚举、`git log/ls-tree`、全盘 `*noop*` 搜索和 zip 搜索均未找到。因此逐对的原始 `summary*.json` / `samples.jsonl`、每臂 config/worktree/runner hash/golden hash、执行时间戳都无法读取;JSON 中这些字段全部为 `null`,没有推断填充。

实际可用的本地来源:
- `acceptance-runs/c4-07-noop/combined_evidence.json` 与 `verdict.json`:L3 聚合 median、improvement_pct、3 个 pair improvement、workload_sha256。
- `acceptance-runs/c4-07-noop/REPORT.md`:campaign id、“3 AB/BA pairs”、500 samples。
- `experiments/microbenchmark/campaigns/state.json`:c3-aa-preflight 历史 A/A 中位值(非 noop campaign)。
- `experiments/microbenchmark/calibration.json`:10 对 A/A 噪声包络。
- `acceptance-runs/c4-07-noop/l2/summary-noop-l2.json`:探索性 L2 单次运行的 MAD/P95/P99/有效样本与 golden digest(非 L3 配对数据)。
- `source_identity.json`、当前 `golden/manifest.json`、本地 `microbench/workloads.py` / `benchmark_scheduler.py`:身份与 hash 交叉核对。

计算方法:ns→us 除以 1000;校验 `improvement_pct = (baseline - candidate)/baseline * 100`(S1: 55.571%,与 55.57 一致);`pair_improvements[index]` 只按数组下标映射为 pair 1/2/3,**不等于已验证的执行顺序**。

## 关键发现(三档结论)

**有证据支持**
1. S1 的 +55.57% 超出校准噪声:校准 10 对 A/A 的 S1 最大摆动 4.382%、MAD 0.925%;报告值是 12.7 倍最大摆动,最大单对 +60.705% 是 13.9 倍;且高于配置的 S1 min_improvement_pct=5。
2. 异常由 **baseline 臂偏慢**驱动,不是 candidate 臂异常快:历史 A/A S1 baseline 68.295/67.564 us、candidate 68.395/68.585 us;L3 聚合 S1 candidate 67.58 us(历史 0.985–0.988 倍),baseline 152.103 us(历史 2.227–2.251 倍)。S2 同型:baseline 192.806 us vs A/A 157.733 us,candidate 152.055 us vs A/A 155.398 us。
3. 大幅 pair 级偏离**并非 S1 专属**:S2 有 +21.136% 与 +49.899%,S6 单对 +53.639% 但聚合仅 +0.335%。
4. 该数字不是已验证性能增益:noop 源码改动 + 双峰 pair 结果 + 上述基线异常,且 `REPORT.md` 本身声明该值为独立异常、非已验证增益。

**证据不足**
- 冷启动(第一对/第一轮 S1 系统性偏离):无逐批时间戳、首样本数据与已验证顺序。
- 计时边界一致性:L3 每臂 config/runner hash 缺失;仅在 L2 记录中 runner hash 与本地 `benchmark_scheduler.py` 一致。
- GC 策略一致性:L2、校准、A/A 均为 `off_timed`,L3 每臂值为 null;现有记录未见不一致,但无法验证 L3。
- CPU 频率/后台负载:本地无遥测、运行时 affinity 或负载记录。
- 错误导入:L1 build probe 显示候选 scheduler 从候选工作区加载(sha `3041a6e3`),候选身份 sha `64410645` 在三份派生记录中一致;L3 运行时模块路径/hash 缺失。
- 归档串用:L3 每臂 worktree/golden hash 缺失。正向交叉核对:L3 workload_sha256 与本地 `workloads.py` 一致;L2 runner hash 与本地 `benchmark_scheduler.py` 一致;L2 六个 golden output digest 与当前本地 manifest 全部一致(manifest 文件字节历史值 `de24a6ad` 与当前 `aa54d703` 不同,差异在元数据而非场景 digest)。这些都不能验证 L3 的臂配对。
- 执行顺序偏差:仅有“3 AB/BA pairs”文字;S1 pair 值 [+55.57, -1.324, +60.705] 呈双峰,与顺序效应相容但无法定位。

**未发现**
- 在本地可得的派生证据中,未发现候选身份 hash 不一致、workload 定义 hash 不一致、runner hash 不一致或 golden 场景 digest 不一致。此项仅表示“现有记录未见”,不代表 L3 已验证。

## 建议(供综合判断,本任务未执行)
若需对“污染与否”下最终结论,必须拿到本地缺失的正式 campaign 原始目录,按 pair 读取 baseline/candidate 的逐样本分布、首样本与时间戳、每臂 config/worktree/golden/runner hash;或在服务器上做 D1–D4 对照 pilot(由另一路 worker 执行)。在此之前,S1 +55.57% 应标记为 `INVALID_FOR_ACCEPTANCE_PENDING_RAW_EVIDENCE`,不得作为优化收益。

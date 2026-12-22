# F-02 Patch 候选排序报告(只读分析,不含执行)

- 日期:2026-12-22
- 证据来源:`experiments/analysis/f01-hotspot-review.md`(9 进程波动汇总、源码逐项分析、mixed 归因失真实证)、`/tmp/micro-src` pinned 源码、`experiments/profiling-v2/*` summary/raw.prof。
- 前提纪律:**cProfile 占比高 ≠ 可优化**。每个候选必须先过"占比里有多少是 profiler 每 call 开销 / 停顿归因 / 必要工作"的核查(下表"核查点"栏),未通过的占比一律按修正值计。

---

## 1. 候选清单与核查点

### C1 get_num_blocks_to_allocate 两层包装(coordinator.py:47 + single_type:59)

- 证据强度:中高。三场景一致出现(coordinator+single_type 合计 decode 7.6%、prefill 11.9%、mixed 名义 29.4%/**修正 ≈3-4%**),ncalls 与请求一一对应(每请求每步 1 次),机制确定。
- **核查点(占比高≠可优化)**:① mixed 的 27% 已实证为停顿归因失真(f01 §3.5),不得计入收益;② 两层**无重复计算**,只有 1 个多余 Python 帧 + isinstance(触发 abc 两层 check)+ 空 `sum(genexpr)`;③ 无 profile 单帧 ≈0.1-0.2 µs,64 次/iter → 收益 <2%。收益按"小而确定"计。
- 修改规模:小(1-2 文件、<20 行)。正确性风险:低(保留 CrossAttentionManager 分支与多 group 语义)。

### C2 allocate_slots 的 decode 路径(kv_cache_manager.py:192)

- 证据强度:高(share)但逐项低(可去工作)。decode 15.1% 三重复极差 0.13,稳定。
- **核查点**:① 15.1% 是 tottime 口径,callee 已单列 ≈12%,自身 ≈2.5 µs/call 主要是语句+帧+profiler 开销;② 逐项冗余为:空 `new_computed_block_list` 的 tuple(genexpr) 构造(243-244,decode 恒空)、`assert not any(...)`(278)、`remove_skipped_blocks` 对 full-attention 的 no-op 两帧(252)、与 `get_new_blocks` 的双容量检查(270 vs block_pool.py:181);③ 每项 <0.5 µs,总和 <3%。它占比高是因为它是**分配必经聚合点**,不是单点浪费。
- 修改规模:中(1 文件多处)。正确性风险:中高(容量/不变量主路径,所有场景共享)。

### C3 _make_cached_request_data → get_block_ids 每步全量重建(scheduler.py:661 + kv_cache_manager.py:54)

- 证据强度:高。decode 链路合计 ≈13-14%(5.30 + 4.45 + ≈2.0 genexpr + ≈1.5 all),且 f01 §3.4 确认存在**真实重复计算**:每步为每个 RUNNING 请求重建 tuple/list,重拷 ≈8/9 个不变的 block_id。
- **核查点**:① 仅 decode/mixed 受益(prefill 新请求不走此路径,mixed 中只有 1.6%);② 收益要扣除 get_block_ids 中"必要的新块拷贝"与调用本身;③ 无 profile 估计 3-6%(decode);④ 增量缓存引入新的失效面(见风险)。
- 修改规模:中。正确性风险:中偏高(输出契约 `SchedulerOutput.scheduled_cached_reqs`;allocate/free/preemption/重算 所有路径的失效维护)。

### C4 popleft_n(kv_cache_utils.py:290)

- 证据强度:中(占比)/高(机制)。已实证为逐元素循环(kv_cache_utils.py:307-314)但**已是单次遍历的批量实现**,n=1(decode)/≈8(prefill)/≈4.5(mixed 均值)。
- **核查点**:① 无逐元素 `popleft()` 函数调用链(批量化已存在);② per-call 0.75-1.4 µs 中大头是 profiler 开销与指针追逐;③ 数据结构为手写双向链表的根因是 O(1) 中间删除(kv_cache_utils.py:205-222 docstring),换 deque/list 会破坏 `remove()` 与 LRU 驱逐顺序;④ n==1 快路径等常数级改动收益 ≤2%。
- 修改规模:小。正确性风险:低-中(free list 不变量)。

---

## 2. 排序(证据强度 × 收益上限 × 修改规模 × 正确性风险,各 1-5,5 最好/最小)

| 候选 | 证据强度 | 收益上限(修正后) | 修改规模小 | 正确性风险低 | 综合排序 |
|---|---|---|---|---|---|
| **C1 两层包装快速路径** | 4 | 2(<2%) | 5 | 5 | **1(推荐首刀)** |
| C3 block_ids 增量重建 | 5 | 4(3-6%,decode) | 3 | 3 | 2(次选/后续) |
| C2 allocate_slots 去帧 | 4 | 3(<3%,多项合计) | 3 | 2 | 3 |
| C4 popleft_n | 3 | 2(≤2%) | 5 | 4 | 4 |

排序理由:C3 的真实收益上限最高,但失效面横跨 preemption/free/重算路径,第一刀不宜;C1 虽然收益上限小,但**机制单一、行为等价性可用现有单测+Golden 全量校验、回滚是单点**,是满足"最小、可归因、可回滚"约束的首选;C2/C4 列为观察项,待 C1 的 L3/L4 流程验证归因方法后再评估。

---

## 3. 推荐 Patch:C1 get_num_blocks_to_allocate 单 group 快速路径

### 3.1 具体修改点

文件:`/tmp/micro-src/vllm/v1/core/kv_cache_coordinator.py`(对应源码,不改 /tmp,改动在隔离 worktree 注入)。

现状(kv_cache_coordinator.py:47-76,节选):

```python
def get_num_blocks_to_allocate(self, request_id: str, num_tokens: int,
                               new_computed_blocks: tuple[list[KVCacheBlock], ...],
                               num_encoder_tokens: int) -> int:
    num_blocks_to_allocate = 0
    for i, manager in enumerate(self.single_type_managers):
        if isinstance(manager, CrossAttentionManager):
            num_blocks_to_allocate += manager.get_num_blocks_to_allocate(
                request_id, num_encoder_tokens, [])
        else:
            num_blocks_to_allocate += manager.get_num_blocks_to_allocate(
                request_id, num_tokens, new_computed_blocks[i])
    return num_blocks_to_allocate
```

草案(等价改写,行为不变):

```python
def get_num_blocks_to_allocate(self, request_id: str, num_tokens: int,
                               new_computed_blocks: tuple[list[KVCacheBlock], ...],
                               num_encoder_tokens: int) -> int:
    managers = self.single_type_managers
    if len(managers) == 1:
        manager = managers[0]
        if type(manager) is not CrossAttentionManager:   # 快速路径:单 group 全注意力
            return manager.get_num_blocks_to_allocate(
                request_id, num_tokens, new_computed_blocks[0])
    # 通用路径:保持原语义(多 group / cross-attention)
    num_blocks_to_allocate = 0
    for i, manager in enumerate(managers):
        if isinstance(manager, CrossAttentionManager):
            num_blocks_to_allocate += manager.get_num_blocks_to_allocate(
                request_id, num_encoder_tokens, [])
        else:
            num_blocks_to_allocate += manager.get_num_blocks_to_allocate(
                request_id, num_tokens, new_computed_blocks[i])
    return num_blocks_to_allocate
```

要点:
1. 快速路径用 `type(manager) is not CrossAttentionManager`(精确类型)避免 abc 两层 `__instancecheck__`;通用路径保留 `isinstance` 以兼容子类。
2. 调用方(kv_cache_manager.py:263-268)与被调方(single_type:59-86)**均不动**,diff 只落在一个函数。
3. 同型改进(可选第二刀,不在本 Patch 内):coordinator.allocate_new_blocks(coordinator.py:93-116)的同构 genexpr 路径;为保持可归因,本 Patch 不捎带。
4. 注入方式沿用现有 `microbench/inject_candidate.py` 机制(patch 注入隔离 worktree,不碰 /tmp/micro-src 与已安装 wheel)。

收益声明(诚实边界):消除 1 个 Python 帧 + isinstance/abc 检查 + 多 group 循环开销,每请求每步一次;预期无 profile 收益 <2% schedule 时间(见 f01 §3.1 Amdahl 上限)。本 Patch 的首要价值是**验证"微改动 → 无 profile 可测差异"的归因流水线**,而非大额提速。

### 3.2 针对性单元测试设计

放在候选 worktree 的 tests 下(模式对齐现有 microbench 单测),全部离线 CPU 跑:

1. `test_gnbta_single_group_equivalence`:随机 500 组 `(num_tokens∈[1,2048], len(new_computed_blocks)∈[0,4])`,断言新实现与"原实现拷贝(参考副本)"逐次相等。
2. `test_gnbta_multi_group_sum`:构造 2 个 FullAttention manager(或 1 cross + 1 full)的 coordinator,断言求和路径结果与原实现一致(覆盖 71-72 的 num_encoder_tokens 分支)。
3. `test_gnbta_cross_attention_branch`:注入 CrossAttentionManager mock,断言走 `num_encoder_tokens` 参数且 `new_computed_blocks` 传 `[]`。
4. `test_gnbta_evictable_computed_blocks`:prefix caching 场景下构造 `ref_cnt==0 且非 null` 的 computed block,断言 `num_evictable_computed_blocks` 计入(single_type:83-85 语义未被快路径破坏)。
5. `test_allocate_slots_end_to_end`:与上游 `tests/v1/core/test_vllm_kv_cache_manager.py` 同型,断言 allocate_slots 返回块数与原实现一致。

### 3.3 验证流程(smoke → standard → 正式 L3/L4)

全部无 profile 测量(与 cProfile 数据严格分离),环境 = `presets.SERVER_PYTHON/.SERVER_CPU/.SERVER_ENV`(串行 CPU8:`taskset -c 8`,OMP/MKL/OPENBLAS=1,offline 变量):

1. **L1 单测**:§3.2 全部通过;Golden 单元不回归(S1-S6 output_sha256 不变)。
2. **L2 smoke**(preset smoke,10 warmup/30 samples):S4+S5 全跑通,Golden 100% valid,`gc-policy=off_timed`;样本量不足以判定性能,只验正确性与工具链。
3. **L3 standard A/A + A/B**(preset standard,20/100):
   - 先跑 baseline-vs-baseline A/A(现有 pair_deltas 流程),确认当对运行在本机噪声容差内(阈值取 calibration.json 校准值);
   - 再跑 paired baseline-vs-patch:S4(prefill)、S5(mixed)、以及 **S7-D decode 微基准**(见 §4,decode 是 C1 次要但 C2/C3 主要目标场景,必须一并观测);
   - 判定:pair delta 中位数方向与 Amdahl 预测一致(小幅为正/零),且 |delta| 不超过 A/A 噪声带的 2×;**不允许**把噪声带内的差异报告为收益。
4. **L4 正式**(preset formal,50/500,off_timed,独立 Golden manifest):S4/S5/S7-D 三场景 paired 验收,输出 verdict 文件;结论含"与预测上限(<2%)一致性"检查——若实测显著超过 2%,按异常排查(profiler 证据 vs 实测矛盾)而非直接庆祝。

### 3.4 回滚方案

- Patch 以单一 diff 文件经 inject_candidate 注入,**默认不落盘**:每次运行前注入、运行后由 driver 恢复 worktree(git checkout 或恢复脚本),服务器源码基线(/tmp/micro-src)与本地仓库全程不变。
- 回滚触发条件:任一 L1 单测失败 / Golden 摘要不匹配 / L3-L4 出现 A/A 带外负 delta。
- 回滚动作:driver `--rollback` 移除注入并重跑 L2 smoke 确认恢复;保留注入前后的 samples.jsonl 与 verdict 作为证据对。
- 由于修改集中在 coordinator.py 单函数,亦可手工 `git diff | git apply -R` 单文件回滚,无需触碰 kv_cache_manager.py / single_type_kv_cache_manager.py。

---

## 4. Decode/Mixed 正式微基准设计文档(设计,不执行)

对照现有 S1-S6(`microbench/workloads.py:9-35`)与正式协议(`microbench/benchmark_scheduler.py` docstring 与 presets.py)设计两个独立场景,补齐现有基准只覆盖 prefill 类路径的缺口:

### 4.1 工作负载定义(追加进 workloads 表,风格对齐)

```python
"S7-D": {"queued_requests": 64, "prompt_tokens": 128, "max_num_seqs": 128,
         "max_num_batched_tokens": 8192, "kind": "decode"},
"S8-M": {"queued_requests": 128, "prompt_tokens": 128, "max_num_seqs": 128,
         "max_num_batched_tokens": 8192, "kind": "mixed"},
```

- S7-D:与 S4 同 token 预算,但状态推进到 decode(每 RUNNING 请求每步 1 token)——对应 F01-D 的负载语义,直接对齐 allocate_slots/_make_cached_request_data 的 decode 热点。
- S8-M:与 S5 同规模,64 decode + 64 prefill 混合——对应 F01-M。
- 记录字段照现有约定:queue 大小、prompt 长度、max_num_seqs、budget 全部落 summary。

### 4.2 状态构造(复用 profile_v2 的合法转换,移入 benchmark 路径)

- 每个样本独立 `build_state()`(构造/析构在计时区外,对齐 benchmark_scheduler.py 现有保证)。
- decode/mixed:计时区外先执行 1 次**未计时** `schedule()` 建立 RUNNING,再用 `profile_v2.advance_running_requests()` 显式推进 1 个 simulated token(append output ids + mirror spec_token_ids + num_computed_tokens += 1),完整保留 transition_records 与合法转换校验(prompt ≤ after ≤ prompt+max_tokens)。边界声明与 SIMULATION_NOTE 相同:单 token 演化,不模拟多步/采样/CUDA。

### 4.3 Golden

- 扩展 `experiments/microbenchmark/golden/manifest.json`:为 S7-D/S8-M 各冻结一条记录——`expected_state`(scheduled_request_ids 有序+order、num_scheduled_tokens、total、waiting/running counts+order、finished/preemptions)+ `output_sha256`(`summarize_state` 摘要,现成)。
- 冻结动作在**变更前**的基线源上执行一次(freeze_golden 流程),之后所有 run 以该 manifest 为独立 Golden;正式运行 Golden 为强制项。
- 每次 timed sample 的输出先过 Golden(计数+SHA-256),invalid 样本剔除并记录 reason,不进统计。

### 4.4 A/A 校准

- 新场景必须先过 A/A:baseline-vs-baseline paired 运行(同机同 preset),复用 `microbench/pair_deltas.py` 与校准策略(`calibration_policy.py`),容差取 `experiments/microbenchmark/calibration.json` 已校准阈值;若 S7-D/S8-M 的 A/A 带宽超过既有容差,先调样本量/预热,不改容差。
- A/A 通过后,候选评估按 C1 §3.3 的 paired A/B 协议执行。

### 4.5 原始样本记录

- 每样本一行 `samples.jsonl`:{sample_id, wall_ns(原始,不做预处理), valid, digest, reasons};摘要只含从原始样本派生的统计(mean/median/p95/stdev),禁止只落 summary。
- 附加诊断流:`gc-events.jsonl`(gc 事件时间线)、spikes 记录(超过 p50×K 的样本标记;现有 d1-cpu8/d4-w* 目录同型)。
- summary 携带 config fingerprint(workloads 表 hash、preset、gc policy、golden manifest hash、runner 源 hash),供 campaign driver 验批。

### 4.6 执行环境与样本计划

- `taskset -c 8` + `presets.SERVER_ENV`(OMP/MKL/OPENBLAS_NUM_THREADS=1、PYTHONHASHSEED=42、HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE=1、HF_HUB_CACHE=cache/test-fixtures)、`.venv/bin/python`。
- preset 沿用:`smoke` 10/30、`standard` 20/100、`formal` 50/500;正式(acceptance)一律 `--gc-policy off_timed`。
- 明确不执行:本文档仅设计;实际运行需按验收协议(C4-01/02)申请运行窗口与预算。

---

## 5. 未做事项(边界)

- 未修改任何 vLLM 源码(/tmp/micro-src 与 worktree 只读);临时诊断脚本已从服务器 /tmp 与本地清理。
- 未运行正式性能实验;§3.5 的两次最小诊断仅为解释占比异常,不作为收益证据。
- 未 git commit;文档位于本地 `experiments/analysis/`。

# F-01.5 热点证据复核报告(只读分析)

- 日期:2026-12-22
- 数据源:服务器 `~/experiments/inference-optimization-agent/experiments/profiling-v2/{prefill,decode,mixed}_r{1,2,3}/`(每目录 `summary.json` + `stats.csv` + `raw.prof`),共 9 个进程(3 场景 × 3 重复)。
- 源码基线:`/tmp/micro-src`(pinned vLLM,只读,行号均以此为准)。
- 本报告只做统计复核与源码静态/最小诊断分析;未修改 vLLM 源码,未运行正式性能实验。诊断过程中的两个临时脚本(单次状态构造检查、150 次迭代逐迭代计时)仅写 `/tmp`,已删除。

---

## 1. 统计口径与 cProfile 开销声明

### 1.1 pct_of_schedule_time 的定义

由 `microbench/profile_v2.py` 的 `extract_stats()`(profile_v2.py:298-337)产生:

```
pct_of_schedule_time = 该函数的 tottime / schedule() 的 cumtime × 100
```

其中:

- **tottime**:该函数自身代码耗时,**不含**它调用的子函数耗时(子函数单独计)。
- **cumtime**:该函数自身 + 全部子调用的累计耗时。
- `schedule() 的 cumtime` 的取法(profile_v2.py:305-308):对 pstats 中所有函数名为 `schedule` 的条目求 cumtime 之和。由于 profile 的 enable/disable 括号只包住 `scheduler.schedule()`(profile_v2.py:415-419),`schedule()` 是唯一的被测入口,其 cumtime ≈ 全部被 profile 的时间。因此**所有函数的 pct_of_schedule_time 之和 ≈ 100%**(顶层 `schedule` 自身的 tottime 也占其中一份)。
- 附带口径:`time_per_call_s = tottime/ncalls`;`time_per_request_s = tottime/该 run 全部 scheduled requests`。

### 1.2 cProfile 开销声明(解读边界)

1. cProfile 对**每一次 Python/C 函数调用**注入事件;每个函数的 tottime 中都含 profiler 自身的分派开销(经验上每 call 事件约 1-2 µs)。**调用次数越多、函数越碎,占比膨胀越严重**。
2. tottime/cumtime **不是墙钟时间**:不得用它们推算 TTFT/TPOT/吞吐;正式性能测量必须走无 profile 的 `benchmark_scheduler.py`(与本次数据严格分离,见 summary.json notes)。
3. 停顿归因失真:GC / 内存分配器停顿发生在哪一帧,就记到哪一帧的 tottime 上。被测状态每迭代重建、对象量大,周期性停顿会被"随机地"记到当时栈顶的叶子函数——占比在重复运行间不稳定(本文 §3.3 给出实测证据)。
4. 因此:**占比排序只用于定位"哪些链路值得查",不构成收益证明**。任何候选必须先回答"占比里有多少是 profiler 开销/停顿归因"(见 F-02 报告的核查点)。

### 1.3 被测场景与工作负载

| 场景 | label | workload | 每次迭代的调度构成 |
|---|---|---|---|
| prefill | F01-P | S4(64 req × 128 tok,budget 8192) | 64 条 prefill(WAITING → RUNNING),9600 = 64×150 |
| decode | F01-D | S4 + stub transition | 64 条 decode(RUNNING,每条 1 token),9600 = 64×150 |
| mixed | F01-M | S5(128 req)+ stub transition | 64 decode + 64 prefill,19200 = 128×150 |

fixture 关键参数(`microbench/scheduler_fixture.py:40-45`):`block_size=16, num_blocks=20000, enable_prefix_caching=False`(即 prefix caching 关闭,`get_computed_blocks` 走 kv_cache_manager.py:171 的空返回快速路径,所有 `new_computed_blocks` 为空)。迭代数 150,预热 10,每次迭代独立 `build_state()`(构造在 profile 括号外)。decode/mixed 的 RUNNING 状态由一次未 profile 的 `schedule()` + `advance_running_requests()`(显式推进 1 个 simulated token)合法建立。

---

## 2. 波动汇总(9 个进程)

数据来自各 `summary.json` 的 `top`(top 20 by tottime)。pct 单位为 % of schedule cumtime。

### 2.1 prefill(F01-P,基线 cumtime ≈ 0.282-0.284 s / 150 iters)

| 函数 | r1 | r2 | r3 | 均值 | 极差 |
|---|---|---|---|---|---|
| schedule (scheduler.py:177) | 16.736 | 16.979 | 16.760 | 16.83 | 0.24 |
| get_num_blocks_to_allocate (kv_cache_coordinator.py:47) | 8.352 | 8.417 | 8.476 | 8.42 | 0.12 |
| allocate_slots (kv_cache_manager.py:192) | 7.274 | 7.317 | 7.441 | 7.34 | 0.17 |
| popleft_n (kv_cache_utils.py:290) | 6.660 | 6.727 | 6.657 | 6.68 | 0.07 |
| get_new_blocks (block_pool.py:170) | 4.059 | 4.041 | 4.064 | 4.06 | 0.02 |
| get_num_blocks_to_allocate (single_type:59) | 3.473 | 3.480 | 3.432 | 3.46 | 0.05 |
| allocate_new_blocks (single_type:109) | 2.809 | 2.880 | 2.883 | 2.86 | 0.07 |
| save_new_computed_blocks (single_type:88) | 2.254 | 2.241 | 2.210 | 2.24 | 0.04 |
| allocate_new_blocks (coordinator:93) | 2.037 | 1.986 | 2.021 | 2.01 | 0.05 |
| `<genexpr>` (coordinator:112) | 1.815 | 1.775 | 1.888 | 1.83 | 0.11 |
| save_new_computed_blocks (coordinator:78) | 1.439 | 1.393 | 1.427 | 1.42 | 0.05 |

### 2.2 decode(F01-D,基线 cumtime ≈ 0.173-0.174 s / 150 iters)

| 函数 | r1 | r2 | r3 | 均值 | 极差 |
|---|---|---|---|---|---|
| allocate_slots (kv_cache_manager.py:192) | 15.138 | 15.028 | 15.154 | 15.11 | 0.13 |
| schedule (scheduler.py:177) | 13.773 | 13.765 | 13.906 | 13.81 | 0.14 |
| _make_cached_request_data (scheduler.py:661) | 5.271 | 5.261 | 5.362 | 5.30 | 0.10 |
| get_block_ids (kv_cache_manager.py:54) | 4.423 | 4.428 | 4.500 | 4.45 | 0.08 |
| get_num_blocks_to_allocate (single_type:59) | 4.369 | 4.337 | 4.289 | 4.33 | 0.08 |
| allocate_new_blocks (single_type:109) | 4.359 | 4.364 | 4.317 | 4.35 | 0.05 |
| popleft_n (kv_cache_utils.py:290) | 4.219 | 4.169 | 4.162 | 4.18 | 0.06 |
| get_num_blocks_to_allocate (coordinator:47) | 3.244 | 3.160 | 3.237 | 3.21 | 0.08 |
| get_new_blocks (block_pool.py:170) | 3.214 | 3.193 | 3.182 | 3.20 | 0.03 |
| allocate_new_blocks (coordinator:93) | 3.094 | 3.040 | 3.081 | 3.07 | 0.05 |
| `<genexpr>` (coordinator:112) | 2.796 | 2.801 | 2.749 | 2.78 | 0.05 |
| isinstance (+abc 两层) | 2.42 | 2.50 | 2.32 | 2.41 | 0.18 |
| save_new_computed_blocks (coordinator:78) | 2.222 | 2.180 | 2.177 | 2.19 | 0.05 |

### 2.3 mixed(F01-M,基线 cumtime ≈ 0.577-0.593 s / 150 iters)

| 函数 | r1 | r2 | r3 | 均值 | 极差 |
|---|---|---|---|---|---|
| get_num_blocks_to_allocate (single_type:59) | **27.461** | **27.026** | **26.241** | **26.91** | 1.22 |
| schedule (scheduler.py:177) | 12.217 | 12.138 | 12.111 | 12.15 | 0.11 |
| allocate_slots (kv_cache_manager.py:192) | 8.086 | 8.095 | 8.157 | 8.11 | 0.07 |
| popleft_n (kv_cache_utils.py:290) | 4.501 | 4.488 | 4.635 | 4.54 | 0.15 |
| get_new_blocks (block_pool.py:170) | 2.954 | 2.959 | 2.980 | 2.96 | 0.03 |
| get_block_ids (kv_cache_manager.py:54) | 2.883 | 2.887 | 2.929 | 2.90 | 0.05 |
| allocate_new_blocks (single_type:109) | 2.666 | 2.732 | 2.754 | 2.72 | 0.09 |
| len() 内建(193800 次/run) | 2.213 | 2.237 | 2.293 | 2.25 | 0.08 |
| get_num_blocks_to_allocate (coordinator:47) | 1.943 | 2.028 | 1.979 | 1.98 | 0.09 |
| allocate_new_blocks (coordinator:93) | 1.885 | 1.893 | 1.929 | 1.90 | 0.04 |
| `<genexpr>` (coordinator:112, 38400 次) | 1.694 | 1.736 | 1.716 | 1.72 | 0.04 |
| _make_cached_request_data (scheduler.py:661) | 1.606 | 1.586 | 1.626 | 1.61 | 0.04 |
| isinstance (+abc 两层, 38400 次) | 1.60 | 1.67 | 1.66 | 1.64 | 0.07 |
| save_new_computed_blocks (single_type:88) | 1.517 | 1.514 | 1.553 | 1.53 | 0.04 |
| save_new_computed_blocks (coordinator:78) | 1.336 | 1.357 | 1.386 | 1.36 | 0.05 |

结论:三场景内重复运行波动都很小(极差 ≤ 0.24 pct,唯一例外是 mixed 的 single_type:59,极差 1.22 pct,见 §3.3)。占比排序在重复之间是稳定的。

### 2.4 "KV Cache 链路占 40-55%"复算

定义 KV 链路函数集合(分配/回收路径,不含 schedule 自身、不含 _make_cached_request_data):

`allocate_slots + coordinator:47 get_num_blocks_to_allocate + single_type:59 get_num_blocks_to_allocate + coordinator:93 allocate_new_blocks + coordinator:112 <genexpr> + single_type:109 allocate_new_blocks + block_pool:170 get_new_blocks + kv_cache_utils:290 popleft_n + coordinator:78 save_new_computed_blocks + single_type:88 save_new_computed_blocks`

| 场景 | r1 | r2 | r3 | 均值 | 极差 |
|---|---|---|---|---|---|
| prefill | 40.17 | 40.26 | 40.50 | **40.31** | 0.33 |
| decode | 42.66 | 42.27 | 42.35 | **42.43** | 0.38 |
| mixed(名义) | 54.04 | 53.83 | 53.33 | **53.73** | 0.71 |

- **prefill ≈ 40.3%、decode ≈ 42.4%:"40-55%"区间的下半段可复算,成立。**
- mixed 名义 53.7% 落在区间内,但其中 single_type:59 的 26.9 pct **大部分是停顿归因失真**(§3.3 实证):若按 decode/prefill 的 per-call 成本折算(真实 per-call ≈ 0.8-1.0 µs,对应占比 ≈ 3-4 pct),mixed 的 KV 链路修正值约 **30%**。因此 **"mixed 的 KV 链路占 55%"不可作为优化收益依据**;mixed 的名义高占比主要来自 19200 次/ run 的调用次数 × cProfile 每 call 开销,以及被记入叶子帧的周期性停顿。

---

## 3. 源码逐项分析(pinned 源码,行号为 /tmp/micro-src 实测)

### 3.1 get_num_blocks_to_allocate(两层包装:kv_cache_coordinator.py:47 + single_type_kv_cache_manager.py:59)

**调用关系**(与 raw.prof caller 链一致):
```
Scheduler.schedule (scheduler.py:177/253、474)
  └─ KVCacheManager.allocate_slots (kv_cache_manager.py:263-268)
       └─ KVCacheCoordinator.get_num_blocks_to_allocate (coordinator.py:47-76)
            └─ SingleTypeKVCacheManager.get_num_blocks_to_allocate (single_type:59-86)
```
每 schedule 步对每个被调度请求恰好调用 1 次(prefill/decode 9600 次/run = 64 req × 150 iters;mixed 19200 = 128 × 150)。上层 `allocate_slots` 每请求也恰好 1 次。coordinator:47 的 cumtime(如 mixed 0.196 s)≈ 自身(0.011)+ single_type:59(0.173)+ isinstance/abc(0.014)。

**逐层做了什么**:
- coordinator.py:66-76:`for i, manager in enumerate(self.single_type_managers)` 循环;每 manager 一次 `isinstance(manager, CrossAttentionManager)`(68 行,触发 abc 两层 `__instancecheck__`,decode 中 38400 次/run);然后转发调用。
- single_type:59-86:`cdiv(num_tokens, self.block_size)`(76)、两个 `len(...)`(77-78,dict `req_to_blocks` 查找 + list len)、对 `new_computed_blocks` 的 `sum(<genexpr>)`(83-85)。

**数据结构**:`req_to_blocks: defaultdict[str, list[KVCacheBlock]]`(single_type:47-48);`new_computed_blocks: tuple[list, ...]`。

**是否重复计算?——结论:无重复计算,但有重复调度开销。** 两层各做不同的工作(一层选 manager,一层算数),不重复;但在本项目实测的单 KV group 配置下,coordinator 层纯属转发:每请求每步多付 1 个 Python 帧 + 1 次 enumerate 循环 + 2 次 isinstance(+abc 命中)。single_type 层的 `sum(genexpr)` 在 `enable_prefix_caching=False` 下对**恒为空**的列表建生成器帧(实测 mixed 19200 次/run,tottime 0.0025 s,纯开销)。另外 `allocate_new_blocks` 有同样的两层+genexpr 模式(coordinator:93/112),genexpr 在 mixed 中 38400 次/run(每 allocate_new_blocks 调用产生 2 个 genexpr 帧的现象,来自 tuple(...) 组装)。

**状态依赖**:`req_to_blocks[request_id]`、`block_size`(构造期常量);调用前已由 `remove_skipped_blocks`/`save_new_computed_blocks` 之外的顺序保证一致。

**正确性风险(若优化)**:必须保留 CrossAttentionManager 分支(num_encoder_tokens 路径,coordinator:71-72)与多 group 求和语义;`num_evictable_computed_blocks`(83-85)在 prefix caching 开启时有真实语义,不能随手删。

**理论优化方向与 Amdahl 上限**:单 group 快速路径(见 F-02 报告的 Patch 草案)可消除 1 帧 + isinstance + 空 genexpr。profiled 占比:decode 7.6%(coord 3.2 + st 4.3)、prefill 11.9%。**但占比里约 1-1.5 µs/call 是 profiler 开销**(最小诊断:单次 fresh 状态下实测 per-call cumtime ≈ 2.1 µs,150 次迭代重跑 per-call 中位 1.52 µs;无 profile 的单帧成本约 0.1-0.2 µs)。即使整层消除,无 profile 收益上限 ≈ 64 次/iter × ~0.3 µs ≈ 20 µs/iter,对 decode ~1.15 ms/iter 的 schedule 而言 <2%。

### 3.2 allocate_slots(kv_cache_manager.py:192,decode 15.1% / prefill 7.3% / mixed 8.1%)

**调用关系**:唯一调用方是 `Scheduler.schedule` 两处——RUNNING 循环(scheduler.py:253-256,decode 路径,不传 new_computed_blocks)与 WAITING 循环(scheduler.py:474-482,prefill 路径,传 computed blocks)。它调 `remove_skipped_blocks`(252)、`coordinator.get_num_blocks_to_allocate`(263)、`block_pool.get_num_free_blocks`(270)、`block_pool.touch`(276,enable_caching 时)、`coordinator.save_new_computed_blocks`(284)、`coordinator.allocate_new_blocks`(287);decode 场景实测 9600 次/run,每 RUNNING 请求每步 1 次。

**decode 路径的实际工作序列**(prefix caching 关闭时):`remove_skipped_blocks`(对 full-attention manager 是空转,但仍付 2 帧:coordinator:163 + single_type:287)→ 空 `new_computed_block_list` 构造(243-244,每调用一个 tuple + 1 genexpr 帧)→ `min()`(259)→ 两层 get_num_blocks_to_allocate → `get_num_free_blocks`(270)→ `assert not any(...)`(278,再付 1 帧)→ save_new_computed_blocks(2 帧)→ allocate_new_blocks(2 帧 + genexpr)→ `KVCacheBlocks(new_blocks)` 构造(293)。

**数据结构/状态依赖**:全部状态在 BlockPool(free list + evictor)与 req_to_blocks;`num_tokens_need_slot = min(num_computed + num_new + lookahead, max_model_len)`(259-261)。

**正确性风险**:这是分配主路径,容量检查(270-272)与 `get_new_blocks` 内的二次检查/raise(block_pool.py:181-183)构成双保险;任何"跳过 remove_skipped_blocks/断言"的优化必须论证不变量。

**理论优化方向与 Amdahl 上限**:可去的都是**帧开销**(空 tuple 快路径、any 断言合并、remove_skipped_blocks 的 no-op 快速返回、双容量检查二选一)。profiled 15.1% 中,callee 已单独计约 12%,自身 15.1% 基本就是 ~2.5 µs/call 的帧+语句开销;无 profile 收益为全部去帧总和的量级,估 <3% schedule 时间。**占比高 ≠ 单点可优化:它高是因为"它是所有分配调用的必经聚合点"。**

### 3.3 popleft_n(kv_cache_utils.py:290)——专项检查:是否逐元素循环?

**是逐元素循环,且这是设计使然。** 源码(kv_cache_utils.py:304-321):

```python
curr_block = self.fake_free_list_head.next_free_block
ret = []
for _ in range(n):            # 307:逐元素循环
    assert curr_block is not None
    ret.append(curr_block)     # 309
    last_block = curr_block
    curr_block = curr_block.next_free_block
    last_block.prev_free_block = None   # 313
    last_block.next_free_block = None   # 314
...
self.fake_free_list_head.next_free_block = curr_block  # 319
```

- **数据结构**:`FreeKVCacheBlockQueue` 是手写双向链表(kv_cache_utils.py:205-255,带 fake head/tail;类 docstring 明确:选链表而非 deque 是为了支持 O(1) 中间删除,即任意块的 `free()`)。`popleft_n` 单次遍历弹出 n 个节点,没有 n 次 `popleft()` 函数调用——**它已经是"批量化"的正确实现**,逐元素只是链表本身的逐节点指针操作。
- **调用关系**:`single_type:109 allocate_new_blocks → block_pool:170 get_new_blocks → popleft_n`(caller 链实测一致);每请求每步 1 次,n = 新增块数:decode n=1,prefill n≈8(128 tok/16),mixed 平均 ≈ 4.5(mixed_r1 raw.prof:popleft_n 触发 85800 次 list.append / 19200 次调用)。
- **每请求次数与调用次数**:与 allocate_slots 同频;`list.append` 热点(mixed 153000 次/run)即来自这里 + req_blocks.extend。
- **重复计算点**:无重复计算;成本在指针追逐与 per-node 5 条语句,cache 不友好。
- **状态依赖**:链表不变量(prev/next 链、fake 头尾、`num_free_blocks` 计数);`remove()`(323)依赖中间删除能力,这是不能换成纯 deque/list 栈的根本约束。
- **正确性风险**:中。任何替代结构必须同时支持 O(1) 头部批量弹出与 O(1) 中间删除,并保持 LRU 驱逐顺序语义。
- **理论优化方向与 Amdahl 上限**:profiled 占比 decode 4.2% / prefill 6.7% / mixed 4.5%;per-call 0.75-1.4 µs(含 profiler 开销,decode 每调用只弹 1 块)。可行的微优化只有常数级(如 n==1 快路径、去 assert),无结构性收益;**上限 ≤2% 无 profile schedule 时间**。

### 3.4 _make_cached_request_data(scheduler.py:661,decode 5.3% / mixed 1.6% / prefill 未进 top20)

**专项检查:是否每次全量重建?**

- **调用关系**:`schedule()` 尾部一次性调用(scheduler.py:573-579),每 schedule **1 次**(decode/mixed 各 150 次/run;prefill 场景全部为新请求、走 `NewRequestData.from_request`,故不出现)。caller 链:.schedule → _make_cached_request_data(1 帧)。
- **每请求次数**:函数体对 `itertools.chain(running_reqs, resumed_reqs)` 逐请求循环(scheduler.py:675-696),每 RUNNING 请求每步执行 1 轮;每轮调 `req_to_new_blocks[req_id].get_block_ids(allow_none=True)`(694-695)。
- **"全量重建"的判定:是逐请求重建,而非重建整批状态;真正的重复计算在 get_block_ids。** decode 场景:每步对 64 个 RUNNING 请求各调一次 `KVCacheBlocks.get_block_ids`(kv_cache_manager.py:54-69),它做 `tuple([blk.block_id for blk in group] for group in self.blocks)`——**每步为每个请求重新分配 tuple + list 并重拷全部 block_id(≈9 个/decode 请求)**,而其中 8 个 id 与上一步完全相同、本步只新增 1 块。callee 链 `get_block_ids(4.45%) + km:69 <genexpr>/<listcomp>(≈2.0%)+ builtins.all(allow_none 判断,≈1.5%)` 合计 ≈ 8% profiled,叠加自身 5.3%,decode 中该链路 ≈ 13-14%。
- **数据结构**:输入 `req_to_new_blocks: dict[str, KVCacheBlocks]`(本步新块),输出 `CachedRequestData` 的并行 list(req_ids/new_token_ids/new_block_ids/num_computed_tokens,scheduler.py:669-672)。
- **状态依赖**:`num_scheduled_tokens`、`scheduled_spec_decode_tokens`、`req.num_computed_tokens`、`self.use_pp`/`self.connector`。
- **正确性风险**:中偏高。输出进入 `SchedulerOutput.scheduled_cached_reqs`,是模型侧恢复 KV 上下文的契约;增量缓存 block_ids 必须在 allocate/free/preemption/重算 所有路径上保持与 `req_to_blocks` 一致,且 `allow_none=True` 语义(全空组返回 None)不能丢。
- **理论优化方向与 Amdahl 上限**:为 RUNNING 请求持久化 block_ids(或在 KVCacheBlocks 上做增量 append),每步只补新块。profiled 收益上限 decode ≈ 13-14%(去掉重复拷贝与部分帧后,现实估计 3-6% 无 profile schedule 时间,decode 是主要受益场景);mixed/prefill 收益小(新请求路径不经过它)。

### 3.5 mixed 场景 single_type:59 = 27% 的异常:实证为停顿归因失真

这是本次复核最重要的方法论发现,直接约束 F-02 排序:

1. **recorded 数据**(mixed_r1-r3):single_type:59 per-call tottime = 0.1556 s / 19200 = **8.1-8.4 µs/call**;而同一函数、同一唯一调用方(coordinator:47)在 decode 为 0.79 µs/call、prefill 1.03 µs/call。同配置下不可能有 8 倍的真实代码差异。
2. **最小诊断(单次 fresh 状态,本次复核在服务器只读执行)**:mixed 一次 profiled `schedule()` 中,single_type:59 128 次调用 cumtime 仅 0.000264 s(≈2.1 µs/call,典型 profiler 开销);参数实测分布为 `(num_tokens=130, n_new_computed=0, n_req_blocks=8) ×64` 与 `(128/64, 0, 0) ×64+1`——**`new_computed_blocks` 恒为空(enable_prefix_caching=False),`sum(genexpr)` 是纯空转**。
3. **150 次迭代重跑(逐迭代计时,同 profile_v2 流程)**:single_type:59 per-call 均值 1.51 µs(中位 1.52,p90 1.65,最大 1.99);同时观察到 **10/150 次迭代出现 19.7-28.6 ms 的周期性停顿**(decode 亦有 18.5 ms 级)。停顿落在哪一帧的 tottime 上是不稳定的——recorded 的三次 mixed run 恰好把它记到了 single_type:59(该函数每迭代被调用 128 次,成为"栈顶概率最高的叶子"之一),我的重跑则记到了别处。
4. **推论**:mixed 的 26.9% single_type:59 占比中,≈23 pct 是停顿+profiler 开销的归因产物;真实算法成本为 O(1)(cdiv + 2×len + 空 sum)。**凡引用"mixed KV 链路 55%"作为收益依据的推理必须撤回**(修正后 ≈30%,其中仍有相当比例的 per-call profiler 开销)。

---

## 4. 结论(四个函数关键发现摘要)

| 函数 | 调用频率(每请求每步) | 重复计算/冗余 | 数据结构 | 无 profile 收益上限(估) | 正确性风险 |
|---|---|---|---|---|---|
| get_num_blocks_to_allocate(两层) | 1 次 | 无重复计算;有 1 帧+isinstance+空 genexpr 的重复调度开销 | defaultdict→list | <2%(decode/prefill) | 低 |
| allocate_slots(decode) | 1 次 | 聚合点,多个可去的小帧(空 tuple、any 断言、no-op remove_skipped、双容量检查) | BlockPool/req_to_blocks | <3% | 中(主路径) |
| popleft_n | 1 次(批 n≈1-8) | **确认为逐元素循环但已是批量实现**,无重复计算;成本是指针追逐 | 手写双向链表(fake 头尾) | ≤2% | 中(不变量) |
| _make_cached_request_data | 每步 1 次,内部每 RUNNING 请求 1 轮 | **真实冗余:get_block_ids 每步全量重拷 block_ids(≈8/9 个 id 不变)** | KVCacheBlocks(tuple of list) | 3-6%(decode) | 中偏高(输出契约) |

- "KV 链路 40-55%"在 prefill(40.3%)/decode(42.4%)可复算;mixed 名义 53.7% 含归因失真,修正 ≈30%。
- decode 场景的单帧成本被 cProfile 放大约 3-10 倍;所有"去帧"类优化的真实收益都在个位数百分比,必须用无 profile 微基准 + A/A 校准归因。
- 最有真实冗余证据的重复计算点是 **_make_cached_request_data → get_block_ids 的每步全量 block_ids 重建**(§3.4);最小、最可归因的第一刀 Patch 见 F-02 报告推荐(coordinator 单 group 快速路径)。

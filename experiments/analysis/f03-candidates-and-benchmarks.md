# F-03 第二个真实源码优化候选:收益空间实测验证 + S7-D/S8-M 正式微基准设计

- 日期:2026-12-24
- 执行环境:所有脚本与计时均通过 `ssh -o BatchMode=yes chunge` 在服务器
  `~/experiments/inference-optimization-agent` 上运行(`.venv/bin/python`, Python 3.10.12,
  `taskset -c 8`, `SERVER_ENV`, `gc-policy` 等价于 `off_timed`);
  **禁止在本机 Windows 跑任何 python/脚本**,本机仅做文件编辑、scp 同步与 git commit。
- 源码基线:`/tmp/micro-src`(pinned vLLM 0.10.2,只读,全文行号均以此为准);
  未修改 `/tmp/micro-src`,未修改公共 vllm 环境,未跑 GPU,未写死任何判定,未合并候选,未删除历史。
- 前置文档:`experiments/analysis/f01-hotspot-review.md`(热点复核与 mixed 归因失真实证)、
  `experiments/analysis/f02-patch-candidates.md`(C1 排序与 S7-D/S8-M 草案)。
- 本报告数据来源(服务器绝对路径):
  - 源码:`/tmp/micro-src/vllm/v1/core/{sched/scheduler.py,kv_cache_manager.py,kv_cache_coordinator.py,single_type_kv_cache_manager.py,block_pool.py,kv_cache_utils.py,sched/request_queue.py}`、`/tmp/micro-src/vllm/v1/request.py`、`/tmp/micro-src/tests/v1/core/utils.py`
  - cProfile 证据(仅作定位与口径对照):`~/experiments/inference-optimization-agent/experiments/profiling-v2/{prefill,decode,mixed}_r{1,2,3}/{prefill,decode,mixed}/raw.prof` 与 `stats.csv`、`validation.json`
  - 独立计时脚本与原始数据(无 cProfile):`/tmp/f03_timing.py`、`/tmp/f03_timing_results.json`、`/tmp/f03_timing_stderr.log`
  - 现有基准协议:`~/experiments/inference-optimization-agent/microbench/{workloads.py,presets.py,scheduler_fixture.py,benchmark_scheduler.py,aa_driver.py,pair_deltas.py,calibration_policy.py,freeze_golden.py}`、`~/experiments/inference-optimization-agent/profile_v2.py`、`~/experiments/inference-optimization-agent/experiments/microbenchmark/{golden/manifest.json,calibration.json}`
  - C1 已验证结论:`~/experiments/inference-optimization-agent/acceptance-runs/c4-08-patch001-l4/l4/aggregate.json`

---

## 1. 方法纪律:cProfile 占比与 wall-clock 计时严格分离

### 1.1 为什么必须分离

`profile_v2.py:298-337`(`extract_stats`)的 `pct_of_schedule_time = tottime / schedule().cumtime × 100`。
cProfile 对每个 Python/C 函数调用注入事件(经验约 1-2 µs/call),并会把 GC/内存分配停顿记到停顿发生时的栈顶叶子帧。
`f01-hotspot-review.md §3.5` 已实证:mixed 场景 `single_type:59` 的 27.5% 中约 23 pct 是停顿归因失真
(同函数同调用方在 decode 为 0.79 µs/call、prefill 1.03 µs/call,而 mixed 记录为 8.1-8.4 µs/call;
150 次迭代重跑 per-call 中位仅 1.52 µs,且 10/150 次迭代出现 19.7-28.6 ms 周期性停顿)。
因此 **cProfile 占比只用于定位链路,绝不作为收益证据**。

### 1.2 本次独立计时口径

脚本 `/tmp/f03_timing.py` **不 import cProfile**,仅用 `time.perf_counter_ns()`(wall)与
`time.process_time_ns()`(CPU),计时区内 `gc.disable()`、`finally` 恢复;
每个冗余点做 before/after 等价实现对比,9 轮 AB/BA 交替取中位数(避开停顿),
每个点先做返回值语义一致性断言(结果均为 `result_equal=True`)。
基线 `schedule()` 为 3 轮 × 30 次、每次独立 `prepare_state()` 构造(构造在计时区外),
取每轮中位数再取轮中位数;每个场景使用与 `profile_v2.py` 完全相同的状态构造:
`build_state()` → (decode/mixed)一次未计时 `schedule()` + `advance_running_requests(..., simulated_tokens=1)`。

| 场景 | workload | cProfile cumtime/iter(0.587/0.173/0.284 s ÷ 150) | wall 中位 µs/schedule | CPU 中位 µs/schedule | wall/CPU 偏差 | cProfile 膨胀倍数 |
|---|---|---|---|---|---|---|
| prefill | S4 | 1890 µs | **737.5** | 735.2 | +0.3% | 2.56× |
| decode | S4 | 1155 µs | **433.8** | 431.7 | +0.5% | 2.66× |
| mixed | S5 | 3913 µs | **1116.3** | 1110.6 | +0.5% | 3.51× |

轮中位数明细:prefill wall `[752.6, 734.5, 737.5]`,decode `[433.1, 435.1, 433.8]`,
mixed `[1108.3, 1116.3, 1122.5]` µs。wall≈CPU(偏差 ≤0.5%)说明基线中位不受停顿污染,
cProfile 对短调用函数放大约 2.6-3.5×。下文所有"可省微秒"均以 **wall 中位基线**为分母,
属于**单点隔离上限**:未计 A/B 干扰、缓存/分支预测与跨点重叠,正式收益必须以无 profile 的
S7-D/S8-M paired A/A + A/B 判定。

---

## 2. 五方向源码级收益空间核查(按用户路线优先级 (a)→(e))

### 2.0 调用次数口径(每 schedule 步,来自 `raw.prof` 与源码核对)

| 场景 | `allocate_slots` | `get_num_blocks_to_allocate`(两层) | `get_block_ids` | `len` 内建 | `isinstance` | `popleft_n` 平均 n |
|---|---|---|---|---|---|---|
| prefill(S4) | 64 | 64 | 64(新请求) | 88200 | 19200 | 8 |
| decode(S4) | 64 | 64 | 64(缓存请求) | 107400 | 19200 | 1 |
| mixed(S5) | 128(64 decode+64 prefill) | 128 | 128(64 新+64 缓存) | 193800 | 38400 | 4.5(64×1+64×8) |

`len` 193800 次/mixed 的逐调用方拆分(`mixed_r1/raw.prof` builtins.len callers):
`single_type:59` 38400、`single_type:88` 28800、`scheduler.py:177` 20400、
`request_queue.py:122 __bool__` 19500、`single_type:109` 19200、`request.py:164 num_tokens` 19200、
`request.py:168 num_tokens_with_spec` 19200、`scheduler.py:661 _make_cached_request_data` 9900、
`kv_cache_manager.py:67 <genexpr>` 9600、`kv_cache_manager.py:192` 9600。
其中后三项与前几项在 (a)/(b)/(d) 中重复计数,**不得在 (e) 中重复累加**。

---

### (a) Mixed 场景 KV Cache 重复计算消除

**总体判定:mixed 没有"token 级 KV 重复计算"可消;27.5% 占比高但无冗余可消。**
真实可消的只有分配路径里三处**每调用的重复算术/空容器构造**,且它们对 decode 与 mixed 同样存在。

1. **占比高但无冗余可消:全局混合前缀重复算力 hypothesis**
   - `kv_cache_manager.py:153-190` `get_computed_blocks`:168-171 行在 `enable_caching=False` 时直接返回空列表与 0;
     `kv_cache_coordinator.py:216-223` `KVCacheCoordinatorNoPrefixCache.find_longest_cache_hit` 同样空返回。
   - `scheduler_fixture.py:38-50` 构造 `enable_prefix_caching=False`;`tests/v1/core/utils.py:158-159`
     `create_requests` 在 `same_prompt=False` 下生成 `[i]*num_tokens`,**各请求 prompt 互不相同**。
   - 因此 mixed 中不存在"多个请求共享相同 prefix 却被重复 prefill"的等价可消冗余;
     开启 prefix caching 会改变调度语义与块哈希状态,属于新特性而非等价优化。
   - `single_type:59` 名义 27.5% 已实证为停顿归因失真(§1.1),**不构成 27% 收益空间**。

2. **真实冗余 a1:同一 `allocate_slots` 内重复计算 `cdiv(num_tokens, block_size) - len(req_blocks)`**
   - 函数与行号:`single_type_kv_cache_manager.py:59-86`(`get_num_blocks_to_allocate`,76 行 `cdiv`、
     77-78 行 2×`len`、83-85 行 `sum(genexpr)`)与 `single_type_kv_cache_manager.py:109-131`
     (`allocate_new_blocks`,123 行 `req_to_blocks[request_id]`、124 行同一 `cdiv`、125 行同一 `len(req_blocks)`)。
     调用链:`scheduler.py:253/474` → `kv_cache_manager.py:263/287` → `kv_cache_coordinator.py:47/93` → 上述两函数。
   - 当前实现:两次以相同 `num_tokens_need_slot`(`kv_cache_manager.py:259-261`)、相同 `req_to_blocks[request_id]`
     分别求 `num_required_blocks` 与 `num_new_blocks`;第一次用于容量判断,第二次用于实际分配。
   - 每请求调用次数:1 次 `allocate_slots` = 2 次该计算;每 schedule 64(decode/prefill)/128(mixed)。
   - 精确冗余:1 次 `cdiv` 调用 + 1 次 `defaultdict` 查找 + 1 次 `len` + 减法。
   - 独立计时:`decode 5.186 µs(1.195%)`、`mixed 10.757 µs(0.964%)`、`prefill 4.997 µs(0.677%)`。
   - 正确性风险:低-中;需保证 `get_num_blocks_to_allocate` 与 `allocate_new_blocks` 之间无其他函数修改
     `req_to_blocks[request_id]`(当前 `kv_cache_manager.py:270-288` 之间只有 `save_new_computed_blocks`
     对新请求预置 computed blocks,故 RUNNING 路径可复用,WAITING 路径须在 `save_new_computed_blocks` 之后重算或传参)。
   - 调度语义/精度:无影响(整除与长度均为纯整数)。回归测试:chunked prefill、prefix caching 开/关、
     CrossAttentionManager、多 group、抢占后重算下 `num_blocks_to_allocate` 与 `allocate_new_blocks` 返回块数一致。

3. **真实冗余 a2:`new_computed_blocks` 恒空时的 `sum(<genexpr>)`**
   - 函数与行号:`single_type_kv_cache_manager.py:83-85`。
   - 每 schedule 64/128 次;prefix caching 关闭时 100% 空转,建 1 个生成器帧 + 1 次 `sum` 调用 + 0 次迭代。
   - 独立计时:`decode 6.644 µs(1.531%)`、`mixed 12.936 µs(1.159%)`、`prefill 6.392 µs(0.867%)`。
   - 正确性风险:低;必须保留 `enable_caching=True` 时的 `num_evictable_computed_blocks` 语义(79-82 行注释)。
   - 语义/精度:无影响(prefix caching 开启路径不变)。回归测试:构造 `ref_cnt==0 且非 null` 的 computed block 断言仍计入。

4. **真实冗余 a3:RUNNING(decode)路径空 `new_computed_block_list` 构造与 `assert not any(...)`**
   - 函数与行号:`kv_cache_manager.py:240-244`(`new_computed_blocks is None` 时 `tuple([] for _ in range(len(kv_cache_config.kv_cache_groups)))`)
     与 `kv_cache_manager.py:275-280`(`enable_caching=False` 时 `assert not any(new_computed_block_list)`)。
   - 每 schedule 仅 RUNNING 路径 64 次(decode 64,mixed 64,prefill 0);每调用构造 1 tuple + 1 genexpr + 1 `len` + 1 `any` + 1 genexpr。
   - 独立计时:`decode 19.101 µs(4.403%)`、`mixed 18.822 µs(1.686%)`、`prefill ~0`。
   - 正确性风险:低(可用构造期常量 `EMPTY_BLOCK_LIST` + `enable_caching=False` 时跳过断言)。
   - 语义/精度:无影响。回归测试:prefix caching 开/关、多 group 下 `allocate_slots` 输出块数不变。

**方向 (a) 隔离上限(非重叠 a1+a2+a3):decode `30.93 µs / 7.13%`、mixed `42.51 µs / 3.81%`、prefill `10.69 µs / 1.45%`。**
注意 mixed 的名义 "KV 链路 55%" 与 "single_type:59 27.5%" 均**不可**作为本方向收益依据。

---

### (b) Decode 阶段 block 分配快速路径

**判定:占比高主要因 `allocate_slots` 是必经聚合点,逐项冗余均为帧/空转开销,无结构性重复计算。
C1 已走完正式四级别流程并回滚(最佳 E2E 吞吐 +0.523%,见 `c4-08-patch001-l4/l4/aggregate.json`),
其隔离计时上限(2.97% decode)显著高于实测 E2E 收益,说明隔离上限到端到端存在明显衰减。**

1. **b1a(C1 已完成):`kv_cache_coordinator.py:47-76 get_num_blocks_to_allocate`**
   - 当前实现:67 行 `enumerate(self.single_type_managers)`、68 行 `isinstance(manager, CrossAttentionManager)`
     (触发 `abc.py:117 __instancecheck__` + `_abc._abc_instancecheck` 两层)、71-75 行转发。
   - 每请求每步 1 次;每 schedule 64/128 次。精确冗余:单 group 全注意力下 1 次 enumerate + 2 次 isinstance/abc。
   - 独立计时(C1 等价快路径,保留 coordinator 帧):`decode 12.866 µs(2.966%)`、`mixed 26.714 µs(2.393%)`、
     `prefill 13.806 µs(1.872%)`;连 coordinator 帧一并消除的上界 `b1a2`:decode `16.619 µs(3.831%)`。
   - 与 C1 实测对照:L4 最佳 E2E throughput +0.523%(E2 128x2),E1 为 -0.070% → **隔离上限不能外推为 E2E 收益**。
   - 风险:低;需保留 CrossAttentionManager 分支(71-72 行 `num_encoder_tokens`)与多 group 求和。
   - 回归测试:同 `f02-patch-candidates.md §3.2` 五项单测 + Golden S1-S6 不回归。

2. **b1b(未做):`kv_cache_coordinator.py:93-116 allocate_new_blocks` 同构生成器包装**
   - 当前实现:112-116 行 `tuple(manager.allocate_new_blocks(...) for manager in self.single_type_managers)`,
     每行 1 次 `isinstance(manager, CrossAttentionManager)`(114 行)。
   - 每请求每步 1 次;64/128 次/schedule。精确冗余:单 group 下 1 个生成器帧 + 1 次 tuple 构造 + 2 次 isinstance/abc。
   - 独立计时(保留 coordinator 帧的单 group 快路径):`decode 20.637 µs(4.757%)`、`mixed 40.671 µs(3.643%)`、
     `prefill 20.001 µs(2.712%)`。
   - 风险:低;多 group 与 CrossAttentionManager 分支需保留(114-115 行 `num_encoder_tokens` 选择)。
   - 语义/精度:无影响(仅包装形式)。回归测试:多 group 拼装、cross-attention、`num_new_blocks<=0` 返回 `[]`。

3. **b2:`remove_skipped_blocks` 对 FullAttentionManager 的 2 帧空转**
   - 函数与行号:`kv_cache_manager.py:252-253` → `kv_cache_coordinator.py:163-174` → `single_type_kv_cache_manager.py:287-290`(`pass`)。
   - 每 `allocate_slots` 1 次;64/128 次/schedule。冗余:coordinator 循环帧 + manager no-op 帧( sliding window 场景有真实语义)。
   - 独立计时:`decode 7.659 µs(1.765%)`、`mixed 14.467 µs(1.296%)`、`prefill 7.334 µs(0.994%)`。
   - 风险:中(仅当所有 manager 均为 FullAttentionManager 时可跳过;`SlidingWindowManager` 继承基类的实现需核实)。
   - 语义/精度:无影响(等价 no-op)。回归测试:sliding window 场景的 skipped-block 回收。

4. **b3:`save_new_computed_blocks` 在 RUNNING 路径的空列表空转**
   - 函数与行号:`kv_cache_manager.py:284-285` → `kv_cache_coordinator.py:78-91` → `single_type_kv_cache_manager.py:88-107`
     (99-107 行:RUNNING 请求已在 `num_cached_block` 中,仅 `assert len(new_computed_blocks)==0`)。
   - 每 RUNNING 请求每步 1 次;64 次/schedule(decode/mixed),prefill 0 次。
   - 独立计时:`decode 13.420 µs(3.093%)`、`mixed 12.663 µs(1.134%)`。
   - 风险:低(调用前已知 `new_computed_block_list` 全空时跳过)。语义/精度:无影响。
   - 回归测试:新请求首次 `save_new_computed_blocks` 仍须执行 `req_blocks.extend`。

5. **b4:`get_num_free_blocks` 双容量检查**
   - 函数与行号:`kv_cache_manager.py:270-272` 与 `block_pool.py:181-183`(`get_new_blocks` 内二次检查)。
   - 每 `allocate_slots` 1 次冗余调用;64/128 次/schedule。
   - 独立计时:`decode 6.345 µs(1.463%)`、`mixed 11.551 µs(1.035%)`、`prefill 5.204 µs(0.706%)`。
   - 风险:中高(容量保护主路径,双保险是防御性设计;去掉一层须证明无 TOCTOU/多线程修改窗口)。语义/精度:无影响。
   - 回归测试:free blocks 恰好不足 / 恰好足够的边界、抢占循环、OOM 返回 None。

**方向 (b) 隔离上限(非重叠 b1a+b1b+b2+b3+b4):decode `60.93 µs / 14.04%`、mixed `106.07 µs / 9.50%`、
prefill `46.37 µs / 6.29%`;扣除已验证无收益的 C1 后 decode `48.06 µs / 11.08%`。
这些是"可去微帧的算术和",不是可实现的端到端收益;按 C1 实测衰减经验,单项现实收益应按个位数百分比谨慎估计。**

---

### (c) 批量 block 获取与管理

**判定:`popleft_n` 占比高但无结构性冗余可消——它已经是单次遍历的正确批量实现。**

- 函数与行号:`kv_cache_utils.py:290-321` `FreeKVCacheBlockQueue.popleft_n`,307-314 行逐节点循环;
  数据结构定义见 `kv_cache_utils.py:205-225` docstring(手写双向链表 + fake head/tail,为支持 `remove()` 的 O(1) 中间删除与 LRU 驱逐顺序)。
  调用链:`single_type:109` → `block_pool.py:170-197 get_new_blocks`(185 行 `popleft_n`)→ `popleft_n`。
- 每请求每步 1 次;n=1(decode 64 次)、n=8(prefill 64 次)、mixed 为 64×1 + 64×8 = 128 次(总 576 块/schedule)。
- 精确冗余:**无重复计算**;逐元素循环是链表指针操作的必然,没有 n 次 `popleft()` 函数调用链。
  唯一可去的是 n==1 时的 `ret=[]` + `for _ in range(n)` + `assert curr_block is not None` 的常数帧开销;
  换成 `collections.deque` 会破坏 O(1) 中间删除与 LRU 语义,**不可行**。
- 独立计时(c1 n==1 快路径):`decode 14.723 µs(3.394%)`、`mixed 14.981 µs(1.342%)`;
  c2(含 n==1 快路径 + 真实 n 分布):`mixed 13.557 µs(1.214%)`;prefill(n 恒为 8)仅 `0.209 µs(0.028%)`。
  注意 mixed 中 c1 是 c2 的子集,**不可相加**。
- 正确性风险:中(链表不变量:prev/next 链、fake 头尾、`num_free_blocks` 计数、`remove()` 与 `append_n()` 兼容)。
- 调度语义/精度:无影响(LRU 顺序与块 ID 分配顺序完全等价)。
- 回归测试:`FreeKVCacheBlockQueue` 单测(popleft_n n=0/1/n、remove 中间节点、append_n、空队列)、
  prefix caching 开/关下 eviction 顺序与 Golden 摘要一致。

附:`kv_cache_coordinator.py:176-182 get_blocks` 在 WAITING 路径(`scheduler.py:524-525`)返回实时 `req_to_blocks` 列表引用
(不拷贝),`KVCacheBlocks.__add__`(`kv_cache_manager.py:34-38`)仅在 KVConnector 路径使用,本 fixture 下无冗余可消。

---

### (d) Cached request data 增量构建(`_make_cached_request_data` / `get_block_ids`)

**判定:五个方向中唯一具备"结构性重复计算 + ≥5% 局部可省空间"的候选,推荐作为第二个真实源码优化候选。**

- 函数与行号:
  - `sched/scheduler.py:573-579` 每 schedule 调用 1 次 `_make_cached_request_data`;
  - `sched/scheduler.py:661-708` `_make_cached_request_data`,675-696 行对
    `itertools.chain(running_reqs, resumed_reqs)` 逐请求循环,694-695 行
    `req_to_new_blocks[req_id].get_block_ids(allow_none=True)`;
  - `kv_cache_manager.py:54-69` `KVCacheBlocks.get_block_ids`:67 行
    `if allow_none and all(len(group) == 0 for group in self.blocks)`,69 行
    `tuple([blk.block_id for blk in group] for group in self.blocks)`;
  - 对比 WAITING 新请求路径:`scheduler.py:568-572` `NewRequestData.from_request(...get_block_ids())`,
    每新请求 1 次,此为**首次全量构建,无冗余可消**。
- 每 schedule 调用次数:decode 64 次缓存请求 get_block_ids;mixed 64 次缓存 + 64 次新请求
  (仅 64 次缓存请求可增量);prefill 0 次缓存请求。
- 精确冗余:decode 每步每个 RUNNING 请求重建 `tuple + list` 并遍历全部 `KVCacheBlock` 对象取 `.block_id`
  (本 fixture 中 8→9 个 block_id/请求),其中 **8/9 与上一步完全相同,本步只新增 1 块**;
  同时 67 行 `all(len(group)==0 ...)` 每请求再建 1 个生成器帧。
  `f01-hotspot-review.md §3.4` 记录的 cProfile 链路 = `_make_cached_request_data` 5.30% +
  `get_block_ids` 4.45% + listcomp/genexpr ~2.0% + `builtins.all` ~1.5% ≈ **13-14%**,
  与本次 wall-clock 实测 43.5 µs / 433.8 µs = **10.03%** 互相印证。
- 独立计时(mixed/decode 均 64 请求):
  - `d1_get_block_ids_safe`(维护每请求 `cached_ids`,每步 `list.copy()` + `append(1)` 保持输出所有权):
    `decode 43.508 µs(10.029%)`、`mixed 39.398 µs(3.529%)`;
  - `d1_get_block_ids_opt`(持久缓存列表原地 append,理论上限,需输出契约改造):
    `decode 44.664 µs(10.295%)`、`mixed 41.682 µs(3.734%)`;
  - 另 `_make_cached_request_data:678-679` 的 `len(spec_decode_tokens.get(rid, ()))` 可省 `0.657 µs(decode)` / `0.566 µs(mixed)`(见 e1)。
- 正确性风险:**中偏高**。输出进入 `SchedulerOutput.scheduled_cached_reqs`(`scheduler.py:583-585`),
  是模型侧恢复 KV 上下文的契约。增量缓存必须在所有路径上失效/同步:
  `allocate_slots`、`free`(`kv_cache_manager.py:305-313`)、抢占(`scheduler.py:257-284`)、
  重算/resume、`sliding window` 的 `null_block` 替换、prefix caching 命中、`use_pp` 与 `connector`。
  最小风险实现**不持久化输出列表**:仍按请求维护 `block_id` 缓存,每步输出 `list(cached) + [new]` 的新列表,
  保持 `allow_none=True` 语义(全空组返回 None),且仅对 `scheduled_running_reqs` 启用。
- 调度语义/精度:**均无影响**(block_id 序列逐元素等价,只改变构建方式;不改变调度顺序、预算、token 计数或数值计算)。
- 所需回归测试:
  1. S1-S6 Golden 全量摘要不变;S7-D/S8-M 冻结 Golden(§5)不变;
  2. 随机 500 组多步 decode 序列,断言增量 `new_block_ids == KVCacheBlocks.get_block_ids(allow_none=True)`;
  3. 抢占 + resume 后缓存失效重同步;
  4. `free`/abort 后同 request_id 复用不泄漏旧 id;
  5. prefix caching 开/关、`use_pp=True`、`connector` 占位路径、`NullBlock`/sliding window 组;
  6. 输出列表所有权测试(调用方修改返回 list 不得污染内部缓存)。

---

### (e) 减少 Python 内建函数调用(`len` 等在 mixed 被调用 ~194k 次)

**判定:193800 次 `len` 中绝大多数是必要调用;只有少量"可消除的调用帧链"与已被 (a)/(b)/(d) 覆盖的重复 len,不存在"批量删掉 len"的 2.25% 收益。**

- 逐项核查(调用方拆分见 §2.0):
  - `single_type:59`(38400)、`single_type:109`(19200)、`single_type:88`(28800)、
    `kv_cache_manager.py:67`(9600)、`kv_cache_manager.py:192`(9600):
    这些 `len` 的冗余部分已分别归入 a1/a2/a3/b3/d1,**不得重复计入 (e)**。
  - `request.py:164 num_tokens`(19200)与 `request.py:168 num_tokens_with_spec`(19200):
    各属性在 `scheduler.py:211` / `scheduler.py:421` 每请求每步恰好调用 1 次,
    步内无重复求值;仅属性本身的 2 个 `len` 帧无法在不改 Request 契约的前提下消除 → **无冗余可消**。
  - `scheduler.py:177` 20400 次、`scheduler.py:661` 9900 次:
    `len(self.running)`、`len(self.waiting)`、`total_num_scheduled_tokens` 等控制流与预算断言,必要调用 → **无冗余可消**。
  - 真实可消项 **e1**:`scheduler.py:678-679` `num_tokens = num_scheduled_tokens[req_id] - len(spec_decode_tokens.get(req_id, ()))`,
    spec 为空时仍付 dict.get + `len` + tuple 默认参数。独立计时 `decode 0.657 µs(0.151%)`、`mixed 0.566 µs(0.051%)`。
  - 真实可消项 **e2**:`sched/request_queue.py:122-128` `__bool__` 实现 `return len(self) > 0`,
    `__len__` 再调 `super().__len__()` → 每次 `bool(queue)` 付 3 个 Python 帧(mixed/prefill 130 次/schedule,
    对应 `raw.prof` 19500 次 `__bool__`/`__len__`/run)。等价实现 `__bool__` 直接 `return deque.__len__(self) > 0`:
    独立计时 `prefill 12.478 µs(1.692%)`、`mixed 11.188 µs(1.002%)`、`decode 0.233 µs(0.054%)`。
- 正确性风险:e1 低(空 dict 时结果等价);e2 低(仅改变真值判断实现,`FCFSRequestQueue` 与 `PriorityRequestQueue` 均继承 `deque`)。
- 调度语义/精度:无影响。回归测试:spec decode 非空/空、优先级队列与 FCFS 队列的 `__bool__`/`__len__`、`peek_request` 空队列异常。
- 上界声明:builtins.len 自身 profiled 2.25%(0.01299 s / 0.587 s)是 193800 × 0.067 µs/call 的
  cProfile 事件开销 + C 级 builtin 成本,**不是 2.25% 的真实可省空间**;本次独立计时证实可独立消除的帧链 ≤1.7%。

---

## 3. 独立计时结果总表

所有数值来自 `/tmp/f03_timing_results.json`(2026-12-24T13:53:22,`taskset -c 8`, Python 3.10.12,
9 轮 AB/BA 中位,无 cProfile);"占比"= 可省 µs / 对应场景 wall 基线 µs。
加粗为 ≥5% 的单项。

| 编号 | 冗余点(源码位置) | 每 schedule 调用数 | decode 可省 µs(%) | mixed 可省 µs(%) | prefill 可省 µs(%) | 语义等价 |
|---|---|---|---|---|---|---|
| a1 | `single_type:59/76-78` 与 `:109/124-125` 重复 `cdiv+len` | 64 / 128 / 64 | 5.186(1.195%) | 10.757(0.964%) | 4.997(0.677%) | ✓ |
| a2 | `single_type:83-85` 空 `sum(<genexpr>)` | 64 / 128 / 64 | 6.644(1.531%) | 12.936(1.159%) | 6.392(0.867%) | ✓ |
| a3 | `kv_cache_manager.py:243-244,278` 空 tuple+any | 64 / 64 / 0 | 19.101(4.403%) | 18.822(1.686%) | ~0 | ✓ |
| b1a | `coordinator:47-76` C1 等价快速路径 | 64 / 128 / 64 | 12.866(2.966%) | 26.714(2.393%) | 13.806(1.872%) | ✓ |
| b1a2 | 直接调 single_type(消 coordinator 帧上界) | 64 / 128 / 64 | 16.619(3.831%) | 34.430(3.084%) | 17.233(2.337%) | ✓ |
| b1b | `coordinator:93-116` allocate_new_blocks genexpr 快路径 | 64 / 128 / 64 | 20.637(4.757%) | 40.671(3.643%) | 20.001(2.712%) | ✓ |
| b2 | `coordinator:163-174` + `single_type:287-290` no-op | 64 / 128 / 64 | 7.659(1.765%) | 14.467(1.296%) | 7.334(0.994%) | ✓ |
| b3 | `coordinator:78-91` + `single_type:88-107` 空列表 no-op | 64 / 64 / 0 | 13.420(3.093%) | 12.663(1.134%) | ~0 | ✓ |
| b4 | `kv_cache_manager.py:270` vs `block_pool.py:181` 双检查 | 64 / 128 / 64 | 6.345(1.463%) | 11.551(1.035%) | 5.204(0.706%) | ✓ |
| c1 | `kv_cache_utils.py:290-321` `popleft_n(1)` 快路径 | 64 / 64 / 0 | 14.723(3.394%) | 14.981(1.342%) | ~0 | ✓ |
| c2 | `popleft_n` 真实 n 分布 + n==1 快路径(c1⊂c2) | 0 / 128 / 64 | — | 13.557(1.214%) | 0.209(0.028%) | ✓ |
| **d1-safe** | **`scheduler.py:694-695` + `kv_cache_manager.py:54-69` 增量 block_ids( defensive copy)** | **64 / 64 / 0** | **43.508(10.029%)** | **39.398(3.529%)** | ~0 | ✓ |
| **d1-opt** | **同上,持久缓存原地 append(理论上界)** | **64 / 64 / 0** | **44.664(10.295%)** | **41.682(3.734%)** | ~0 | ✓ |
| e1 | `scheduler.py:678-679` spec len 空字典守卫 | 64 / 64 / 0 | 0.657(0.151%) | 0.566(0.051%) | ~0 | ✓ |
| e2 | `request_queue.py:122-128` `__bool__` 帧链 | 2 / 130 / 130 | 0.233(0.054%) | 11.188(1.002%) | 12.478(1.692%) | ✓ |

**非重叠方向级隔离上限**(仅算术上界,不可跨候选相加,不代表 A/B 实测收益):
(a) decode 7.13% / mixed 3.81%;(b) decode 14.04% / mixed 9.50%(含已验证无收益的 C1);
(c) decode 3.39% / mixed 1.21%;(d) decode 10.03% / mixed 3.53%;(e) prefill 1.69% / mixed 1.05%。

**与 C1 实测的校准提醒**:C1 隔离上限 1.87%(prefill)/2.97%(decode),而正式 L4 最佳 E2E 吞吐仅 +0.523%
(`acceptance-runs/c4-08-patch001-l4/l4/aggregate.json`)。因此上表任何百分比都只能作为**筛选门槛**,
不能作为收益承诺;候选必须经 S7-D/S8-M 的正式 A/A 校准 + paired A/B 才能判定。

---

## 4. 排序与推荐候选

| 排名 | 候选(不合并) | 对应方向 | 局部隔离上限(decode/mixed) | 真实冗余性质 | 修改规模 | 正确性风险 | 结论 |
|---|---|---|---|---|---|---|---|
| **1** | **D1:`_make_cached_request_data` → `get_block_ids` 增量构建** | **(d)** | **10.03% / 3.53%** | **结构性重复拷贝(8/9 id 不变)** | **中(2 文件)** | **中偏高(失效面明确)** | **推荐第二个真实源码候选** |
| 2 | B1b:`coordinator.allocate_new_blocks` 单 group 快路径 | (b) | 4.76% / 3.64% | 生成器+abc 帧开销 | 小(1 函数) | 低 | 观察项 |
| 3 | A3:`allocate_slots` 空 `new_computed_block_list` 常量化 | (a) | 4.40% / 1.69% | 空 tuple/genexpr + any | 小(1 函数) | 低 | 观察项 |
| 4 | C1-pop:`popleft_n` n==1 快路径 | (c) | 3.39% / 1.34% | 帧开销(无结构冗余) | 小(1 函数) | 中 | 观察项 |
| 5 | E2:`RequestQueue.__bool__` 帧链 | (e) | 0.05% / 1.00%(prefill 1.69%) | 3 帧 → 1 帧 | 极小 | 低 | 观察项 |
| — | C1(已完成):`coordinator.get_num_blocks_to_allocate` | (b) | 2.97% / 2.39% | 帧开销 | 小 | 低 | 已走完 L1-L4,最佳 E2E +0.523%,回滚 |

### 推荐理由(仅推荐 D1 一个,不合并其他候选)

1. **唯一达到"局部 ≥5%"门槛的单项**:独立 wall-clock 隔离实测 decode `43.508 µs / 433.8 µs = 10.03%`
   (保守 defensive-copy 版本),理论上限 10.30%;与 cProfile 13-14% 链路占比量级一致,不是 profiler 假象。
2. **冗余真实且机制确定**:`kv_cache_manager.py:69` 每步把全部 `KVCacheBlock` 的 `.block_id` 重新遍历、重分配 list/tuple,
   而 decode 每步仅新增 1 块;不像 (a)/(b)/(c)/(e) 多数点位只是"消几个 Python 帧"。
3. **不改变调度语义、不改变数值精度**:仅改变 `SchedulerOutput.scheduled_cached_reqs.new_block_ids` 的构造方式,
   Golden State 与输出序列逐元素等价,可用现有 Golden 机制直接验证。
4. **风险集中可测**:失效面虽覆盖 allocate/free/preemption/重算,但可通过"保守 defensive copy + 仅 RUNNING 路径启用 +
   请求级缓存与 `req_to_blocks` 同步"控制;回归测试清单已在 §2(d) 给出。
5. **主要受益场景正是现有基准缺口**:decode(S7-D)是现有 S1-S6 未覆盖的纯 decode 路径,
   与 §5 的 S7-D 正式微基准天然配套;mixed(S8-M)仍有 3.53% 局部空间可观测。
6. **诚实边界**:E2E 转化取决于 `schedule()` 在真实 serving step 中的占比,本报告未跑 GPU、不能承诺 ≥5% E2E;
   必须经 S7-D/S8-M 无 profile 的 A/A 校准与 paired A/B 才是有效判定。

---

## 5. S7-D / S8-M 正式微基准设计(仅设计,不执行)

### 5.1 Workload 定义

对照 `microbench/workloads.py:9-35` S1-S6 风格,追加两条(参数保持全部可记录:队列规模、prompt 长度、seq 上限、token 预算):

```python
"S7-D": {"queued_requests": 64, "prompt_tokens": 128, "max_num_seqs": 128,
         "max_num_batched_tokens": 8192, "kind": "decode"},
"S8-M": {"queued_requests": 128, "prompt_tokens": 128, "max_num_seqs": 128,
         "max_num_batched_tokens": 8192, "kind": "mixed"},
```

- S7-D 与 S4 同规模(64 req × 128 tok,预算 8192),但状态推进到纯 decode:每 RUNNING 请求每步 1 token,
  直接对齐 `_make_cached_request_data` / `allocate_slots` 的 decode 热点(对应 F01-D)。
- S8-M 与 S5 同规模(128 req × 128 tok),64 decode + 64 prefill 混合(对应 F01-M)。
- `kind` 为新增语义字段,`scheduler_fixture.build_state`(`scheduler_fixture.py:38-50`)只消费其余 4 个键,
  向后兼容。注意 `workloads.fingerprint()`(`:46-50`)对整表做 SHA-256,追加场景**会改变指纹**,
  因此需在新的 campaign 中启用,不得复用既有 `c3-aa-offtimed-v1` 等 campaign 的配置身份。
- `microbench/presets.py:12 VALID_SCENARIOS` 需同步扩展为包含 `"S7-D", "S8-M"`,
  仍沿用 `PRESETS = {"smoke":(10,30), "standard":(20,100), "formal":(50,500)}`(`:11`)。

### 5.2 `build_state` 与 `advance_running_requests` 状态构造

复用 `profile_v2.py:150-228`(`advance_running_requests`)与 `profile_v2.py:231-256`(`prepare_state`)
的合法转换,移入 `benchmark_scheduler.py` 的计时路径(构造/析构严格在计时区外):

1. `scheduler = build_state(worktree, workload)`(`scheduler_fixture.py:38-50`):
   `create_scheduler(max_num_seqs, max_num_batched_tokens, num_blocks=20000, block_size=16, enable_prefix_caching=False)`
   + `create_requests(queued_requests, num_tokens=prompt_tokens, max_tokens=16)` 逐条 `add_request`。
2. 若 `workload["kind"] in ("decode", "mixed")`:
   - 执行**一次未计时** `warm_output = scheduler.schedule()` 建立 RUNNING(预算 8192/128 = 64 条进入 RUNNING);
   - 调用 `advance_running_requests(scheduler, warm_output, simulated_tokens=1)`:
     `append_output_token_ids([0])` + `spec_token_ids.extend([0])`(镜像 pending spec token,使
     `num_tokens_with_spec - num_computed_tokens == 1`)+ `req.num_computed_tokens = before + 1`;
     逐条校验 `prompt ≤ after ≤ prompt + max_tokens` 与请求在 `scheduler.running` 中;
     保存 `transition` 记录(含 before/after/prompt/max_tokens/num_tokens_with_spec)作为模拟边界声明。
   - `del warm_output`;释放上一样本 output/scheduler 在计时区外。
3. 若 `workload["kind"] == "prefill"`(S1-S6 原样):直接返回 `build_state` 结果,不调用 `advance_running_requests`。
4. 与 `profile_v2.prepare_state` 的差异:后者按场景名查 `PROFILE_SCENARIOS`(`profile_v2.py:49-53`),
   基准路径改为读取 `workload["kind"]`,使 S7-D/S8-M 自描述,避免给 S1-S6 加额外映射表。
5. 模拟边界声明(沿用 `profile_v2.py:83-93 SIMULATION_NOTE`):单 token 演化,不模拟多步 decode 演进、
   sampling 与 CUDA 执行;上述 `transition` 记录随 summary 落盘,供审计。

### 5.3 Golden State 生成与校验

- **冻结时机与来源**:在变更前的基线源 `/tmp/micro-src` 上执行一次冻结,写入
  `experiments/microbenchmark/golden/manifest.json` 的 `scenarios["S7-D"]` 与 `scenarios["S8-M"]`
  (结构对齐 `freeze_golden.py:26-63`:`output_sha256` + `expected_state` + `verified` +
  `frozen_from_worktree` / `provenance`)。**不覆盖**现有 S1-S6 与 H2 条目,只追加。
- **校验内容**:`summarize_state(scheduler, output)`(`scheduler_fixture.py:53-79`)生成的
  `scheduled_request_ids`(有序)、`scheduled_request_order`、`num_scheduled_tokens`、
  `total_num_scheduled_tokens`、`waiting_count/order`、`running_count/order`、`finished_count`、
  `preemptions`,以及 `output_sha256`(上述 state 的 SHA-256)。
- **独立语义检查**(追加于 `freeze_golden.py:33-39` 同型):
  `total_num_scheduled_tokens <= max_num_batched_tokens`、`scheduled_request_ids` 有序、
  `preemptions == 0`、S7-D `total_num_scheduled_tokens == 64` 且 `prefill_requests == 0`、
  S8-M `decode_requests == 64` 且 `prefill_requests == 64`(使用 `profile_v2.split_scheduled` 口径)。
- **已有确定性旁证**(非新执行,仅引用既有证据):
  `experiments/profiling-v2/decode_r{1,2,3}/decode/validation.json` 共 450 次迭代全部 valid,
  `output_sha256` 恒为 `82b16f917d0a8e661468bd564345cbe3ac0d2e9fc4a208b28ee1d046658d8bbd`
  (64 req / 64 tokens);
  `experiments/profiling-v2/mixed_r{1,2,3}/mixed/validation.json` 共 450 次迭代全部 valid,
  `output_sha256` 恒为 `dd665042734849ea99d0e2def2bcd2fbb48332b610b6deee0c7dcd53df7991b2`
  (128 req / 8192 tokens,64 decode + 64 prefill,最后一条 prefill 受预算 chunk 到 64 tokens)。
  冻结 S7-D/S8-M 时应复核这两个摘要一致;若不一致须排查状态构造差异,不得直接改写 Golden。
- **运行时校验**:每个 timed sample 的输出先过 Golden(计数 + SHA-256),`valid=False` 的样本剔除并记录
  `reasons`,不进统计;正式运行 Golden 为强制项(`--golden`)。
- **注意**:`summarize_state` 只校验调度逻辑状态,不直接校验 `new_block_ids` 内容;
  针对 D1 候选,须额外在 L1 单测与一次未计时等价性检查中逐请求比对
  `output.scheduled_cached_reqs.new_block_ids` 与基线实现(§2(d) 测试 2),防止 Golden 漏检输出契约回归。

### 5.4 A/A 校准(CPU8 串行、off_timed、5 对 AB/BA、500 样本)

- 环境:`taskset -c 8` + `presets.SERVER_ENV`(OMP/MKL/OPENBLAS_NUM_THREADS=1、PYTHONHASHSEED=42、
  HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE=1、HF_HUB_CACHE=cache/test-fixtures)+ `.venv/bin/python`,
  `--gc-policy off_timed`,`--warmup 50 --samples 500`(formal preset)。
- 执行器:复用 `microbench/aa_driver.py` 的 identity-checked campaign 结构:
  `campaigns/<campaign_id>/campaign.json`(冻结 config_sha256)、`state.json` 原子进度、
  `batches/batch-pairNN-<a|ap>/`、`pairs/pairNN-delta.json`;
  已存在批次仅在 `summary.config_sha256` 匹配、0 invalid、且 `samples.jsonl` 内容校验通过时跳过(`:54-119`)。
- **5 对 AB/BA**:`--pairs 5`,`aa_driver.py:244-248` 交替顺序
  `pair_id` 奇数 `("a","ap")`、偶数 `("ap","a")`(A=基线源,ap=基线源或候选源),以抵消时间漂移;
  `--scenarios S7-D,S8-M`(可同时带 S4/S5 作跨场景参照,但新场景校准需独立统计)。
  每场景 500 样本/批 × 2 变体 × 5 对 = 5000 样本/场景;总 10000 样本(仅 S7-D/S8-M)。
- 统计:`pair_deltas.py`/`aa_driver.pair_delta` 逐对计算
  `improvement_pct = (median_a_ns - median_ap_ns) / median_a_ns × 100`;
  汇总 5 对的 median/MAD/min/max 与 `max_abs_swing_pct`,写入新的校准条目
  (不修改既有 `experiments/microbenchmark/calibration.json`,而是为 S7-D/S8-M 增补独立条目;
  新场景容差先由 5 对 A/A 噪声带宽确定,**不得沿用 S1-S6 容差或写死判定**)。
- 验收门禁:5 对 A/A 全部 valid=100%、`config_sha256` 一致、无身份混用;
  若 A/A 带宽超过既有场景量级(既有 S1-S6 `max_abs_swing_pct` 1.50-4.38%),先调预热/样本量或排查 CPU 噪声,
  不改容差。A/A 通过后才可运行 paired A/B。

### 5.5 原始样本记录字段

沿用 `benchmark_scheduler.py:72-77` 与 `:177-178`,每样本一行 `samples.jsonl`(原始,不做预处理):

| 字段 | 类型 | 说明 |
|---|---|---|
| `sample_id` | int | 0..N-1,每场景独立编号,不得重复 |
| `batch_id` | str | `pairNN-a` 或 `pairNN-ap`,由 driver 注入 |
| `scenario` | str | `S7-D` 或 `S8-M` |
| `elapsed_ns` | int | `time.perf_counter_ns()` 原始差值,有限且 >0;构造/校验/析构在计时区外 |
| `scheduled_requests` | int | 本次 `summarize_state` 的 scheduled_request_ids 长度 |
| `scheduled_tokens` | int | `total_num_scheduled_tokens` |
| `output_sha256` | str | 调度逻辑状态摘要,须等于 Golden |
| `valid` | bool | Golden 校验结果;false 剔除统计并写入 `correctness.json` |
| `state` | dict | `summarize_state` 的完整逻辑状态(id/order/counts/preemptions) |

配套产物:
- `summary-<batch_id>.json`:`config_sha256` + `config`(`scenarios/samples/warmup/gc_policy/golden_manifest_sha256/
  workload_table_sha256/runner_sha256`)、`results[scenario].stats`(median/mean/p95/p99/mad/
  valid_samples/invalid_samples/ns_per_request/ns_per_token)、`correctness`、`workload`、`output_sha256`;
  另附 `simulation_note` 与首次 `transition` 记录(对齐 `profile_v2.SIMULATION_NOTE`)。
- `correctness.json`:逐场景 `reference_sha256` 与 `invalid_sample_ids`。
- 诊断流:`gc-events.jsonl`(GC 事件时间线)与 `spikes-S7-D.json` / `spikes-S8-M.json`
  (超过 p50×K 的样本标记,对齐 `experiments/microbenchmark/aa-calibration/d1-cpu8/spikes-S5.json`)。
- **严禁**只落 summary;summary 必须可由 `samples.jsonl` 重算。

---

## 6. 边界与未做事项

- 未修改 `/tmp/micro-src`、未修改公共 vllm 环境、未跑 GPU、未写死任何判定、未合并候选、未删除任何历史文件。
- 临时脚本 `/tmp/f03_timing.py` 与结果 `/tmp/f03_timing_results.json`、`/tmp/f03_timing_stderr.log` 仅存服务器 `/tmp`,
  不进入仓库;所有计时均为无 cProfile 的独立 wall-clock/CPU 测量,与 cProfile 证据严格分离。
- S7-D/S8-M 仅完成设计,**未冻结 Golden、未跑 A/A、未跑 paired A/B**;
  实际执行需按验收协议(C4-01/02)申请运行窗口与预算。
- 本报告推荐 D1 作为第二个真实源码候选,但**未实施 patch**;实施与四级验收属后续任务。

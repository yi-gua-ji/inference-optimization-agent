# C-3 Microbenchmark Figures(Commit 5.2)

所有数值由 `microbench/plot_results.py` 从本地实验产物读取,无硬编码测量值。每张图输出 SVG(矢量)+ PNG(300 DPI)+ 绘图数据 CSV(`figures/data/`)。蓝色=基线/正式数据,橙色=对照,红色=异常/参考线。

| 图 | 数据来源 | 主要发现 | 结论边界 |
|---|---|---|---|
| fig01_scaling | c3-aa-offtimed-v1 20 进程 × S1~S4 中位数 + scaling-model.json | $T = 63.23 + 10.64N$ µs,$R^2 = 0.9996$;残差子图 | 限固定 128-token 首轮 Prefill、同步 Scheduler;截距是模型估计 |
| fig02_queue_depth | 同上,S4/S5 20 组配对线图 | S5 比 S4 稳定高 **+0.91%**(中位) | 排队规模差异与固定执行顺序混杂,因果留给 H2 |
| fig03_request_granularity | S4 vs S6(同 8192 token)| **−57.5%** 延迟差(20 进程) | 跨工作负载观察,非因果结论;H2 粒度曲线待做 |
| fig04_aa_noise | calibration.json + 10 配对改善率 | 分场景噪声 S1 最大(±4.4%),S6 最小(±1.5%);灰色虚线=验收阈值 | 工程阈值,无统计置信保证 |
| fig05_gc_periodicity | d1-cpu8 100 样本 + d4 五组 warmup 相位 | (a) 对数延迟尖峰每 9 样本;(b) Gen-2 GC 重叠样本与尖峰对齐;(c) 预测(红)/观测(蓝)相位全部一致 | 微基准环境下的测量干扰结论,不直接外推到真实服务 |
| fig06_gc_policy | batch-pcpu-pair01-a(默认 GC)vs d3-offtimed | S5 P95:132.9ms → 0.85ms;S6 中位 1147 → 309µs | 微基准测量污染的对照,非真实服务性能收益 |

正式校准数据(c3-aa-offtimed-v1,60,000 样本)与诊断数据(D1/D3/D4)在图中通过标题明确区分。

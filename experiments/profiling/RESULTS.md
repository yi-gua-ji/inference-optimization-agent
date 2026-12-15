# RTX 4090 Nsight Systems 采集结果

使用 Nsight Systems 2025.6.3、vLLM 0.10.2 和 Qwen3-8B BF16。两组各预热一轮，再按并发 2 测量 16 个请求，每个请求生成 32 个 token。实际输入总量分别为 2028 和 8162 token。统计仅涵盖正式轮的 NVTX 窗口。窗口还包括客户端启动和请求检查，表中 GPU 时间来自窗口内的 CUDA kernel。

| 目标输入 | CUDA kernel 数 | 累计 GPU kernel 时间 | 名称识别为 GEMM/GEMV 的时间 | 未开启跟踪的输出吞吐基线 |
|---|---:|---:|---:|---:|
| 128 token | 196548 | 5426.54 ms | 5047.07 ms（93.0%） | 99.49 token/s |
| 512 token | 196548 | 6046.01 ms | 5590.38 ms（92.5%） | 89.01 token/s |

两组的累计 kernel 时间相差 11.4%。耗时最高的单个算子名称都是同一个 CUTLASS BF16 GEMM，分别占 4067.67 ms 和 4071.98 ms。GEMM/GEMV 分类按完整 kernel 名称匹配 `gemm` 或 `gemvx`。Nsight 跟踪下测得的吞吐分别为 97.29 和 87.69 token/s，原始结果与普通基准分别留存。

每个条件只采集了一轮。采集没有拆分 prefill 和 decode，也未采集 SM 或显存带宽计数器。后续如需定位两种瓶颈，可基于已识别的 kernel 再做针对性采集。

首次 128 token 采集因虚拟环境的可执行目录未加入 PATH 而中止。首次 512 token 采集遇到端口占用，重跑使用端口 8138。两份失败日志均已保存。报告、SQLite、按完整 kernel 名称汇总的数据和基准原始结果见随附归档。

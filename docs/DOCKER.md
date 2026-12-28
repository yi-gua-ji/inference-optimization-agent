# Docker 部署说明

本仓库提供两套互斥的 Compose profile，默认不启动任何服务：

| Profile | 镜像 | 用途 | GPU |
|---|---|---|---|
| `offline` | `ioa:offline`（`python:3.10-slim`） | CPU 只读回放 demo + 单元测试 | 不需要 |
| `live` | `ioa:live`（`nvidia/cuda:12.1.0-runtime-ubuntu22.04`） | 真实 LLM / vLLM GPU 基准与 Agent 运行 | 可选（默认预留 1 卡） |

镜像固定 Python 3.10，安装 `requirements.txt` 与 `requirements-test.txt`，设置 `PYTHONPATH=/app`、工作目录 `/app`、非 root 用户 `ioa`（UID/GID 10001），默认不 `EXPOSE` 任何服务端口。`IOA_LLM_KEY` 只在运行时由宿主环境注入，绝不写入镜像或 Dockerfile。

## 1. 前置条件

- Docker Engine ≥ 24、Docker Compose v2（`docker compose version`）。
- `live` GPU 透传：宿主机 NVIDIA 驱动（CUDA 12.1 对应 ≥ 535）、`nvidia-container-toolkit`，并重启 `docker.service`：

```bash
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
nvidia-smi
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

- 真实 GPU 基准需要 RTX 4090 级别显卡与本地模型权重（如 Qwen3-8B BF16）；`offline` 无需 GPU，也无需模型或 API Key。

## 2. 离线构建与运行（CPU）

```bash
export IOA_UID=$(id -u) IOA_GID=$(id -g)   # 使容器内用户可读宿主源码目录
docker compose --profile offline build offline
docker compose --profile offline run --rm offline
# 仅运行 replay demo 或仅运行单元测试：
docker compose --profile offline run --rm --entrypoint python offline -m ioa.demo --mode replay
docker compose --profile offline run --rm --entrypoint python offline -m unittest discover -q
```

`offline` 以 `.:/app:ro` 只读挂载源码，`/tmp` 为 tmpfs；`INSTALL_VLLM=0` 构建时过滤 `requirements.txt` 中的 `vllm==0.10.2` 行以避免拉取庞大的 CUDA/torch wheel，其余依赖均按原文件锁定版本。若宿主目录权限为 `700`（如 chunge 的 `~`），必须用 `IOA_UID`/`IOA_GID` 与宿主一致，否则容器内非 root 用户无法读取只读挂载的 `/app`。

## 3. Live 构建与运行（可选 GPU）

```bash
mkdir -p models cache agent-runs acceptance-runs
sudo chown -R 10001:10001 models cache agent-runs acceptance-runs
# 若宿主 UID/GID 不是 10001：export IOA_UID=$(id -u) IOA_GID=$(id -g)

export IOA_LLM_KEY='your-key-here'          # 或通过未纳入版本控制的 .env 文件提供
docker compose --profile live build live
# 仅打印 vLLM 启动计划（不执行真实基准）：
docker compose --profile live run --rm live \
  python -m ioa.bench --config configs/bench-512-c2.json --model /app/models/Qwen3-8B --plan
# 去掉 --plan 后才真正启动 GPU 基准；Agent 任务同理自行覆盖 command。
```

`live` 默认 `command` 只输出一行就绪提示，不会自动调用真实 API。若不需要 GPU，删除 `docker-compose.yml` 中 `live.deploy.resources.reservations.devices` 块即可退化为 CPU shell。

### 安全传入 `IOA_LLM_KEY`

- 推荐：宿主 shell `export IOA_LLM_KEY=...` 或本地 `.env` 文件（Compose 自动读取；**不要提交 `.env`**）。
- `live` 的 `entrypoint` 在启动任何命令前检查 `IOA_LLM_KEY` 非空，缺失即报错退出（同时保证 `offline` profile 无需任何密钥即可解析 Compose 配置）。
- `docker compose config` 会展开环境变量，输出中可能包含密钥，请勿把输出贴到日志或工单。
- Dockerfile 中没有 `ARG`/`ENV` 保存密钥；若怀疑泄露，立即在服务端轮换 Key。

## 4. 数据卷布局

| 宿主路径 | 容器内路径 | 挂载 | 内容 |
|---|---|---|---|
| `.` | `/app` | 只读（两个 profile） | 源码、配置、脚本、冻结评测数据 |
| `./models` | `/app/models` | 读写（`live`） | 本地模型权重（Qwen3-8B 等），不进镜像 |
| `./cache` | `/app/cache` | 读写（`live`） | 下载缓存、临时产物 |
| `./agent-runs` | `/app/agent-runs` | 读写（`live`） | Agent 轨迹、G-02 等实验原始证据 |
| `./acceptance-runs` | `/app/acceptance-runs` | 读写（`live`） | 四级验收与 Phase F 冻结证据 |

大体积权重和原始实验数据通过 bind mount 注入，避免镜像层膨胀；容器内外 UID 需一致（默认 10001，可用 `IOA_UID`/`IOA_GID` 覆盖）。

## 5. 已知限制

1. **vLLM wheel / GPU**：`vllm==0.10.2` 的预编译 wheel 依赖 CUDA 12.1 与较新 NVIDIA 驱动，真实吞吐/TTFT 基准在 RTX 4090 上完成；其他显卡可能无法安装或复现冻结基线。`offline` 完全不需要 GPU 与 vLLM。
2. **容器运行时**：vLLM 多进程与 CUDA IPC 对共享内存敏感，必要时为 `docker compose run` 追加 `--shm-size=16g`；若 Agent 任务要通过工具注册中心调用宿主机 Docker，需要额外授权 Docker socket（出于隔离性默认未开启）。
3. **只读挂载与测试**：`offline` 以只读方式挂载源码，部分会写入 `/app` 或依赖 GPU/宿主机真实路径的测试会失败；chunge 宿主机 `python3 -m unittest discover -q` 为 361 项（2 failures、1 error、1 skipped），容器内为 377 项（6 failures、4 errors、28 skipped）。`python -m ioa.demo --mode replay` 在容器内已通过，且为无 GPU/无 API/无密钥的只读回放。
4. **镜像仓库可达性**：chunge 访问 Docker Hub（`registry-1.docker.io`）超时，本次 `offline` 镜像使用本地已缓存的 `docker.m.daocloud.io/library/python:3.10-slim` 作为 `BASE_IMAGE` 覆盖构建；默认 Dockerfile 仍使用官方 `python:3.10-slim`，在可访问 Docker Hub 的环境可直接构建。`live` 的 CUDA 基础镜像未在本地缓存，因此未构建 `ioa:live`。
5. **费用与实验边界**：`actual_cost_usd` 在无价格表时为 `null`；本文档与镜像不包含任何真实 API 调用或 180 次 G-02 实验的重新执行。

## 6. 本次验证状态

在 chunge 上 Docker CLI 29.1.3 与 Compose v2.40.3 可用：

- `docker compose --profile offline config` 与 `IOA_LLM_KEY=... docker compose --profile live config` 均通过；
- `ioa:offline` 镜像构建成功（覆盖 `BASE_IMAGE` 为本地缓存镜像），`python --version` 为 3.10.22，运行用户为 `uid=10001(ioa)`，`python -m ioa.demo --mode replay` 与核心包导入通过；
- `ioa:live` 未构建，仅完成 Compose 配置静态校验；未执行任何真实 API 或 GPU 基准。

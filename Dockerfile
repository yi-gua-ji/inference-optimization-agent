# Inference Optimization Agent image (Python 3.10).
#
# Two build modes:
#   1) CPU / offline (offline compose profile): no GPU, no vLLM wheel needed.
#        docker build --build-arg BASE_IMAGE=python:3.10-slim --build-arg INSTALL_VLLM=0 -t ioa:offline .
#      Skips the vllm==0.10.2 requirement because that wheel pulls CUDA/torch
#      packages which are large and unusable without a GPU.
#   2) Live GPU benchmark / agent: requires NVIDIA driver + nvidia-container-toolkit
#      and an RTX 4090-class GPU for vLLM 0.10.2.
#        docker build --build-arg BASE_IMAGE=nvidia/cuda:12.1.0-runtime-ubuntu22.04 --build-arg INSTALL_VLLM=1 -t ioa:live .
#
# No service port is exposed by default; the container is a batch CLI/toolbox.
# API keys are NEVER baked into the image -- pass IOA_LLM_KEY at runtime only.

ARG BASE_IMAGE=python:3.10-slim
FROM ${BASE_IMAGE}

ARG INSTALL_VLLM=1
ARG DEBIAN_FRONTEND=noninteractive

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        openssh-client \
        python-is-python3 \
        python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-test.txt ./

# Install pinned requirements.txt + requirements-test.txt.
# For CPU/offline builds (INSTALL_VLLM=0) the vllm line is filtered out;
# numpy/pandas/pytest/etc. remain pinned exactly as in requirements.txt.
RUN python -m pip install --no-cache-dir --upgrade pip \
    && if [ "${INSTALL_VLLM}" = "1" ]; then \
         python -m pip install --no-cache-dir -r requirements.txt -r requirements-test.txt; \
       else \
         grep -v -E '^[[:space:]]*vllm([=<>!\[]|$)' requirements.txt > /tmp/ioa-req-cpu.txt \
         && python -m pip install --no-cache-dir -r /tmp/ioa-req-cpu.txt -r requirements-test.txt \
         && rm -f /tmp/ioa-req-cpu.txt; \
       fi

# Non-root runtime user; host bind-mount directories should be writable by UID 10001.
RUN groupadd --gid 10001 ioa \
    && useradd --uid 10001 --gid 10001 --create-home --shell /bin/bash ioa

COPY --chown=ioa:ioa ioa/ ./ioa/
COPY --chown=ioa:ioa agent/ ./agent/
COPY --chown=ioa:ioa evaluation/ ./evaluation/
COPY --chown=ioa:ioa microbench/ ./microbench/
COPY --chown=ioa:ioa skills/ ./skills/
COPY --chown=ioa:ioa campaigns/ ./campaigns/
COPY --chown=ioa:ioa experiments/ ./experiments/
COPY --chown=ioa:ioa configs/ ./configs/
COPY --chown=ioa:ioa tests/ ./tests/
COPY --chown=ioa:ioa scripts/ ./scripts/
COPY --chown=ioa:ioa pyproject.toml 项目书.md README.md ./

USER ioa
WORKDIR /app

# No EXPOSE: offline replay and live benchmarks are batch jobs, not network services.
CMD ["python", "-m", "unittest", "discover", "-q"]

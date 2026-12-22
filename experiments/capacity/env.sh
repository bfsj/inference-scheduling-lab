#!/usr/bin/env bash
# Source from the portable package. No dependency installation or service startup.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export BASE="${BASE:-$(dirname "$ROOT")}"
export VENV="${VENV:-$BASE/venv}"
export MODEL="${MODEL:-$(dirname "$BASE")/models/Qwen3-4B}"
export LOCKS="${LOCKS:-$BASE}"
export PY="${TP_PYTHON:-$VENV/bin/python}"
export PATH="$VENV/bin:$PATH" VIRTUAL_ENV="$VENV"
export ROOT PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_NVML_BASED_CUDA_CHECK=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-fork}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ROOT/runtime-cache}"
export PYTHONUTF8=1 LC_ALL=C.UTF-8
unset PYTHONPATH

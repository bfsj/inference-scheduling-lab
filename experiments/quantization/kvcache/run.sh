#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"/..
if [[ $1 != inside ]]; then
    : "${BASE:?Serving environment and shared lock directory are required}"
    : "${MODEL:?Point MODEL to the BF16 checkpoint}"
    export PATH="$BASE/venv/bin:$PATH" VIRTUAL_ENV="$BASE/venv"
    export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_NVML_BASED_CUDA_CHECK=1
    export VLLM_CACHE_ROOT="$PWD/.vllm" TRITON_CACHE_DIR="$PWD/.triton" CUDA_CACHE_PATH="$PWD/.cuda" TMPDIR="$PWD/tmp"
    unset VLLM_DISABLED_KERNELS PYTHONPATH
    mkdir -p "$TMPDIR"
    gate=../../native/window.py
    [[ ! -f window.py ]] || gate=window.py
    gpu="$1"; tag="$2"; shift 2
    python -Bu "$gate" --groups "$gpu" --locks "$BASE" --idle 15 --wait 180 --limit 2100 --out "$tag" -- \
      bash kvcache/run.sh inside '{out}' "$@"
    exit
fi
out="$2"; shift 2
program=bench_kv.py
if [[ $1 == --long ]]; then
    program=long_text.py
    shift
fi
for arm in "$@"; do
    model="$MODEL"
    case "$arm" in
        gptq*) model="${GQ:-gptq/run01/gptq}";;
        fp8*) model="${FP:-Qwen3-4B-FP8}";;
    esac
    mkdir "$out/$arm"
    echo BEGIN "$arm" "$(date -Is)"
    python -Bu "kvcache/$program" "$model" "$out/$arm" "$arm"
    echo END "$arm" "$(date -Is)"
done

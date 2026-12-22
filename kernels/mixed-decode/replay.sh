#!/usr/bin/env bash
# Run in an environment where the caller has reserved one GPU.
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to the assigned single device}"
[[ "$CUDA_VISIBLE_DEVICES" != *,* ]]
root="$(cd "$(dirname "$0")" && pwd)"
model="$(cd "$1" && pwd)"
[[ "$(basename "$model")" = Qwen3-4B ]]
out="$2"
[[ ! -e "$out" ]]
umask 077
unset PYTHONOPTIMIZE
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTHONDONTWRITEBYTECODE=1 DO_NOT_TRACK=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_NVML_BASED_CUDA_CHECK=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
(cd "$model"; sha256sum -c "$root/model.core.sha256")
export GRID_MODEL_DIGEST="$(sha256sum "$root/model.core.sha256" | cut -d' ' -f1)"
mkdir "$out"
python -B "$root/grid.py" "$model" 4096 "$out/data.jsonl"
python -B "$root/recompute.py" "$out"

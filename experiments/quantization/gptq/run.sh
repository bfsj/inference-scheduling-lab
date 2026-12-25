#!/usr/bin/env bash
# Reserve a monitored, single-device window and measure a new conversion.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
gpu=$1; out=$2; source=$3; fp8=$4; data=$5
test -d "$LOCKS"
export PYTHONNOUSERSITE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_NVML_BASED_CUDA_CHECK=1
mkdir -p tmp
export TMPDIR="$PWD/tmp"
export CUDA_CACHE_PATH="$PWD/.cuda" TRITON_CACHE_DIR="$PWD/.triton"
guard=../window.py
if ! test -f "$guard"; then guard=../../../native/window.py; fi
python -Bu "$guard" --groups "$gpu" --out "$out" --idle 15 --wait 180 --limit 1800 \
  --locks "$LOCKS" -- python -Bu quantize.py "$source" "$data" '{out}' --fp8 "$fp8"
grep GPTQ_OK "$out/run.log"

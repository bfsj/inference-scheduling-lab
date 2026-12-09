#!/usr/bin/env bash
# Run inside a fresh output directory; each dataset gets its own dual-GPU monitor.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python}"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export REPLAY_GPUS="${REPLAY_GPUS:-1,2}"
IFS=, read -r a b <<<"$REPLAY_GPUS"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$a" --query-gpu=uuid --format=csv,noheader),$(nvidia-smi -i "$b" --query-gpu=uuid --format=csv,noheader)"
export PYTHONPATH="$repo:${NANO_VLLM:?set to the fixed nano-vLLM checkout}"
datasets=("$@")
if [ "${#datasets[@]}" -eq 0 ]; then datasets=(tickets conversation toolagent); fi
for dataset in "${datasets[@]}"; do
    mkdir "$dataset"
    (cd "$dataset"
     export SELECTIVE_DATASET="$dataset"
     "$PY" -Bs "$repo/results/fault-v2/pair_monitor.py" "$repo/experiments/selective_study.py" > monitor.log 2>&1)
done

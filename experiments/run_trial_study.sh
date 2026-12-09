#!/usr/bin/env bash
# Run from a new result directory after the CUDA Graph job releases the pair.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export REPLAY_GPUS="${REPLAY_GPUS:-1,2}"
IFS=, read -r a b <<<"$REPLAY_GPUS"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$a" --query-gpu=uuid --format=csv,noheader),$(nvidia-smi -i "$b" --query-gpu=uuid --format=csv,noheader)"
export PYTHONPATH="$repo:${NANO_VLLM:?set the pinned nano-vLLM directory}"
for dataset in tickets conversation; do
    mkdir "$dataset"
    (cd "$dataset"
     export TRIAL_DATASET="$dataset"
     "${PY:-python}" -Bs "$repo/results/fault-v2/pair_monitor.py" "$repo/experiments/trial_study.py" > monitor.log 2>&1)
done

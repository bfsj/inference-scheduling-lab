#!/usr/bin/env bash
# Invoke from a fresh run directory containing src/ and the pinned nano-vLLM checkout in pinned/.
set -euo pipefail
here="$PWD"
model="${MODEL:-/data/optics/JD/SN/models/Qwen3-4B}"
py="${PYTHON:-/home/optics/miniforge3/envs/JD_Pro/bin/python}"
uuid=GPU-525e2e74-7f40-caf7-ad9f-bf067ed324b4
export PYTHONPATH="$here/src:$here/pinned:/data/optics/JD/SN/kv-serving-NhlsnZ/.api-deps"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir data
date -Ins > data/preflight.txt
hostname >> data/preflight.txt
findmnt -T "$here/data" -no SOURCE,FSTYPE,OPTIONS >> data/preflight.txt
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,driver_version,utilization.gpu,memory.used --format=csv >> data/preflight.txt
nvidia-smi --query-compute-apps=pid,gpu_uuid,process_name,used_memory --format=csv >> data/preflight.txt
(cd "$model" && sha256sum config.json model-*.safetensors tokenizer.json) > data/model.sha256
protocol_dir="${HTTP_SLO_PROTOCOL_DIR:-$here/src/results/http-slo-capacity}"
cp "$protocol_dir"/{protocol.json,PROTOCOL.md} data/
"$py" -Bs -m experiments.http_slo_load freeze --model "$model" --count 64 --output data/trace.json
exec "$py" -Bs src/results/cpu-prefix-tier/monitor.py "$uuid" data/monitor -- "$py" -Bs -m experiments.run_http_slo \
  --output data --trace data/trace.json --protocol data/protocol.json --model "$model" --nano pinned

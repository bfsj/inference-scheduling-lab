#!/usr/bin/env bash
set -euo pipefail
here="$PWD"
model="${MODEL:-/data/optics/JD/SN/models/Qwen3-4B}"
py="${PYTHON:-/home/optics/miniforge3/envs/JD_Pro/bin/python}"
uuid=GPU-525e2e74-7f40-caf7-ad9f-bf067ed324b4
export PYTHONPATH="$here/src:$here/pinned:/data/optics/JD/SN/kv-serving-NhlsnZ/.api-deps"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir data
cp frozen/{trace.json,protocol.json,PROTOCOL.md,nano-source.json,model.sha256} data/
(cd "$model" && sha256sum -c "$here/data/model.sha256") > data/model-check.txt
date -Ins > data/preflight.txt
hostname >> data/preflight.txt
findmnt -T "$here/data" -no SOURCE,FSTYPE,OPTIONS >> data/preflight.txt
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,driver_version,utilization.gpu,memory.used --format=csv >> data/preflight.txt
nvidia-smi --query-compute-apps=pid,gpu_uuid,process_name,used_memory --format=csv >> data/preflight.txt
sha256sum frozen/trace.json frozen/protocol.json frozen/PROTOCOL.md measured-sources.tar.gz > data/frozen.sha256
exec "$py" -Bs src/results/cpu-prefix-tier/monitor.py "$uuid" data/monitor -- "$py" -Bs -m experiments.run_http_long_output \
  --output data --trace data/trace.json --protocol data/protocol.json --model "$model" --nano pinned

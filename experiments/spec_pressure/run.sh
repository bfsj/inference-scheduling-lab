#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export MODELS=${MODELS:?set MODELS to the absolute directory containing Qwen3-4B and Qwen3-0.6B}
export TRACE=${TRACE:?set TRACE to short, conversation or toolagent}
: "${GPU:?set the physical GPU index}"
: "${CORES:?set the CPU affinity for taskset}"
[[ "$GPU" =~ ^[0-9]+$ && "$TRACE" =~ ^(short|conversation|toolagent)$ ]]
[[ "${SCRIPT:-main}" =~ ^(main|native_replay)$ ]]
[[ "$MODELS" == /* ]]
export PYTHONNOUSERSITE=1 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONPATH="$PWD/experiments/spec_pressure:$PWD/native"
tag=$1; shift

[[ "$tag" =~ ^[a-zA-Z0-9]+$ ]]
mkdir -p runs
p=runs/$tag
test ! -e "$p" && test ! -e "$p.stop" && test ! -e "$p.host.jsonl" || exit 73
sha256sum native/{window,runtime}.py experiments/spec_pressure/*.{py,sh,json} > "$p.sources"
printf "%s\n" "GPU=$GPU CORES=$CORES TRACE=$TRACE SCRIPT=${SCRIPT:-main} IDLE=${IDLE:-120} WAIT=${WAIT:-3600} bash experiments/spec_pressure/run.sh $tag $*" > "$p.command"
nvidia-smi topo -m > "$p.topo"
python -Bu experiments/spec_pressure/long_host.py "$p" > "$p.host.log" 2>&1 &
pid=$!
trap 'touch "$p.stop"; wait "$pid" || true' EXIT
sleep 1
kill -0 "$pid"
taskset -c "$CORES" python -B native/window.py --out "$p" --locks "${LOCK_DIR:-$PWD}" --groups "$GPU" --idle ${IDLE:-120} --wait ${WAIT:-3600} --limit 4900 --stop "$p.stop" -- python -Bu experiments/spec_pressure/"${SCRIPT:-main}".py '{out}' "$@"

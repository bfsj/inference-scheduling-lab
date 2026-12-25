#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
: "${MODELS:?supply model root}"
: "${CUDA_VISIBLE_DEVICES:?select one monitored device}"
if [[ "$CUDA_VISIBLE_DEVICES" == *,* ]]; then echo 'one GPU only' >&2; exit 2; fi
export PYTHONNOUSERSITE=1 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONPATH="$PWD/experiments/kv_pressure:$PWD/experiments/spec_pressure:$PWD/native"
out=${1:?output directory}
mkdir -p "$out"
sha256sum native/runtime.py experiments/spec_pressure/{workload.py,cases.json} experiments/kv_pressure/*.{py,sh} > "$out/sources-$(date +%s).sha256"
python -Bu experiments/kv_pressure/kv_run.py "$out" "${@:2}"
if [[ -f "$out/custom/done.json" && -f "$out/native/done.json" ]]; then
  python -B experiments/kv_pressure/kv_audit.py "$out"
  python -B experiments/kv_pressure/verify.py --pack "$out"
fi

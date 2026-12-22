#!/usr/bin/env bash
set -euo pipefail
umask 077
source "$(dirname "$0")/env.sh"
cd "$ROOT"
tag="${1:?usage: bash run.sh cap01 0,1}"
group="${2:-0,1}"
limit="${TIME_LIMIT:-2400}"
[[ "$tag" =~ ^[a-zA-Z0-9]+$ && "$group" =~ ^([0-9]+),([0-9]+)$ ]] || exit 64
[[ "${BASH_REMATCH[1]}" != "${BASH_REMATCH[2]}" ]] || exit 64
[[ "$limit" =~ ^[0-9]+$ ]] && (( limit > 0 )) || exit 64
test -x "$PY" && test -d "$MODEL" || { echo "missing VENV or MODEL"; exit 66; }
mkdir -p "$LOCKS" logs results
dir="$ROOT/results/$tag"
[[ ! -e "$dir" && ! -e "logs/$tag.pre" && ! -e "$ROOT/STOP" ]] || exit 73
sha256sum -c freeze.sha256 > "logs/$tag.pre"
"$PY" -B checks.py --model "$MODEL" | tee "logs/$tag.info"
(cd "$MODEL" && sha256sum -c "$ROOT/model.sha256") > "logs/$tag.model"
nvidia-smi topo -m > "logs/$tag.topo" 2>&1 || echo 'topology unavailable'
pin=()
if [[ -n "${TP_CPUS:-}" ]]; then pin=(taskset -c "$TP_CPUS"); fi
guard=
watch=
cancel() {
    if [[ -n "$guard" ]]; then kill -TERM "$guard" 2>/dev/null || true; wait "$guard" || true; fi
    if [[ -n "$watch" ]]; then kill -TERM "$watch" 2>/dev/null || true; fi
    exit 130
}
trap cancel TERM INT
test ! -e "$ROOT/STOP" || exit 75
date -u
"${pin[@]}" "$PY" -B "$ROOT/container_guard.py" --out "$dir" --locks "$LOCKS" --groups "$group" \
   --stop "$ROOT/STOP" --lock-only --idle-zero 0 --idle 0 --wait 0 --limit "$limit" -- \
   "$PY" -Bu "$ROOT/repo/native/slo_bench.py" "$MODEL" '{out}' --tp 2 --route auto --inputs holdout \
   --arms native adaptive mixed512 stepfit --rates 8 12 16 20 24 32 48 --rounds 4 --offset 0 --reps 4 &
guard=$!
"$PY" -B "$ROOT/watch_host.py" "$guard" "$ROOT/logs/$tag.host.csv" &
watch=$!
status=0
wait "$guard" || status=$?
guard=
wait "$watch" || echo 'host pressure telemetry unavailable'
watch=
date -u
echo "BENCH_EXIT $status"
if [[ "$status" != 0 ]]; then exit "$status"; fi
"$PY" -B repo/native/slo_report.py "$dir" > "logs/$tag.audit"
"$PY" -B guard_check.py "$dir" | tee "logs/$tag.ownership"
echo "COLLECTED $tag"


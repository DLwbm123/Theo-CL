#!/bin/bash
# Stage source files, the package and this launcher in an isolated work directory.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
root="$(cd .. && pwd)"
[[ -n "$CUDA_VISIBLE_DEVICES" && -r "$IMAGE_ROOT/train" && -r "$IMAGE_ROOT/test" ]]
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
ulimit -f 120000
if [[ $# -eq 0 ]]; then
    [[ -s "$root/started" ]] || date +%s > "$root/started"
    left=$(( $(cat "$root/started")+10700-$(date +%s) ))
    [[ "$left" -gt 60 ]]
    exec timeout -k 35 "$left" bash start.sh 1
fi
pids=()
for slot in 0 1 2 3 4 5; do
    run="$root/$slot"
    [[ ! -s "$run/record.json" ]] || continue
    mkdir -p "$run/cache/tmp" "$run/cache/cu"
    export RUN_DIR="$run" STREAM_INDEX="$slot" XDG_CACHE_HOME="$run/cache"
    export CUDA_CACHE_PATH="$run/cache/cu" TORCH_HOME="$run/cache/torch"
    export TMPDIR="$run/cache/tmp" TMP="$run/cache/tmp" TEMP="$run/cache/tmp"
    export TRITON_CACHE_DIR="$run/cache/triton"
    python -B -u traces.py >> "$run/run.log" 2>&1 &
    pids+=("$!")
    echo "$!" > "$run/pid"
    echo "worker $slot $! $(date +%s)"
done
err=0
for pid in "${pids[@]}"; do
    if wait "$pid"; then echo "finished $pid $(date +%s)"
    else echo "failed $pid $(date +%s)"; err=1; fi
done
echo "end $err $(date +%s)"
exit "$err"

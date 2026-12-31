#!/bin/bash
# Run in an isolated work directory. One selected GPU, three independent seeds.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
root="$(cd .. && pwd)"
[[ -n "$IMAGE_ROOT" && -n "$CUDA_VISIBLE_DEVICES" ]]
[[ -r "$IMAGE_ROOT/train" && -r "$IMAGE_ROOT/test" ]]
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
ulimit -f 120000
if [[ $# -eq 0 ]]; then
    [[ -s "$root/started" ]] || date +%s > "$root/started"
    left=$(( $(cat "$root/started")+28700-$(date +%s) ))
    [[ "$left" -gt 60 ]]
    exec timeout -k 35 "$left" bash start.sh 1
fi
pids=()
for slot in 0 1 2; do
    run="$root/$slot"
    mkdir -p "$run/cache/tmp" "$run/cache/cu"
    export RUN_DIR="$run" STREAM_INDEX="$slot"
    export XDG_CACHE_HOME="$run/cache" CUDA_CACHE_PATH="$run/cache/cu"
    export TMPDIR="$run/cache/tmp" TORCH_HOME="$run/cache/torch"
    (
        for phase in ${PHASES:-0 1}; do
            [[ "$phase" == 0 || "$phase" == 1 ]] || exit 2
            if [[ ! -s "$run/complete.$phase" ]]; then
                STREAM_PHASE="$phase" python -B -u sweep.py
                date +%s > "$run/complete.$phase"
            fi
        done
    ) >> "$run/run.log" 2>&1 &
    pids+=("$!")
    echo "$!" > "$run/pid"
    echo "worker $slot $! $(date +%s)"
done
code=0
for pid in "${pids[@]}"; do
    if wait "$pid"; then
        for slot in 0 1 2; do
            if [[ "$(cat "$root/$slot/pid")" == "$pid" ]]; then
                echo "finished $slot $(date +%s)"
            fi
        done
    else
        code=1
        echo "failed $pid $(date +%s)"
    fi
done
echo "end $code $(date +%s)"
exit "$code"

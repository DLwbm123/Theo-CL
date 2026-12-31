#!/bin/bash
# Run in an isolated copy with an existing cache and training data.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export RUN_DIR="$(cd .. && pwd)"
export FIRST_DIR="$(cd ../../43 && pwd)"
export DIGITS_ROOT="$(cd ../../data && pwd)/01.npz"
test -n "$IMAGE_ROOT" && test -n "$CUDA_VISIBLE_DEVICES"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$RUN_DIR/work/cache" CUDA_CACHE_PATH="$RUN_DIR/work/cache/cu"
export TMPDIR="$RUN_DIR/work/cache/tmp" TORCH_HOME="$RUN_DIR/work/cache/torch"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
[[ -s ../started ]] || date +%s > ../started
left=$(( $(cat ../started)+7100-$(date +%s) ))
[[ "$left" -gt 60 ]]
ulimit -f 120000
exec timeout -k 20 "$left" python -B -u "$1"

#!/bin/sh
# Run this once per rank under the same ID. SSH transport belongs to the machine.
set -eu
if [ "$#" -lt 3 ]; then
    echo "usage: run_rank.sh SOURCE OUTPUT RUN_ID [trainer options]" >&2
    exit 2
fi
repo=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
base=${STS2_HOME:-/root/autodl-tmp/sts-rl-2}
runtime=$base/runtime311
py=$runtime/cpython-3.11.15-linux-x86_64-gnu/bin/python3.11
source_generation=$1
output=$2
run_id=$3
shift 3
export PYTHONPATH="$repo:$repo/build:$runtime/site-packages"
export LD_LIBRARY_PATH="$repo/build:${LD_LIBRARY_PATH:-}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
exec "$py" -m tools.mps --plans "$base/plans" -- "$py" -m sts2.train \
    "$source_generation" "$output" "$base/kernels-ab2d99b" \
    --cluster "$base/cluster.json" --run-id "$run_id" "$@"

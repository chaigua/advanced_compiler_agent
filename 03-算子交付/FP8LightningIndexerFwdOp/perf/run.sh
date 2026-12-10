#!/usr/bin/env bash
set -euo pipefail
own_dir=$(cd "$(dirname "$0")" && pwd)
run_dir=${1:-/home/db/fp8-lightning-perf-$(date +%Y%m%d-%H%M%S)}
if [ "$#" -gt 0 ]; then shift; fi
task_device=${FP8_DEVICE:-0}
source /home/db/tileops-env/activate.sh
export TILEOPS_PHYSICAL_DEVICE="$task_device"
export TILELANG_CACHE_DIR=/home/db/fp8-lightning-newrepo-20261210/tilelang-cache
export ASCEND_WORK_PATH=/home/db/fp8-lightning-newrepo-20261210/ascend-cache
export XDG_CACHE_HOME=/home/db/fp8-lightning-newrepo-20261210/xdg-cache
python "${FP8_GUARD:-/home/db/tileops-env/bin/npu_guard.py}" run --owner liqianrui/fp8-newrepo --wait 600 --timeout 5400 -- python "$own_dir/run.py" --run-dir "$run_dir" "$@"
cp "$run_dir/result.json" "$own_dir/result.json"

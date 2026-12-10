#!/usr/bin/env bash
set -euo pipefail
own_dir=$(cd "$(dirname "$0")" && pwd)
repo_root=$(cd "$own_dir/../../.." && pwd)
run_dir=${1:-/home/db/fp8-lightning-correctness-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$run_dir"
task_device=${FP8_DEVICE:-0}
source /home/db/tileops-env/activate.sh
export TILEOPS_PHYSICAL_DEVICE="$task_device"
export PYTHONPATH="$repo_root/TileOPs-ascend950/src:$repo_root/TileOPs-ascend950"
export TILELANG_CACHE_DIR=/home/db/fp8-lightning-newrepo-20261210/tilelang-cache
export ASCEND_WORK_PATH=/home/db/fp8-lightning-newrepo-20261210/ascend-cache
export XDG_CACHE_HOME=/home/db/fp8-lightning-newrepo-20261210/xdg-cache
export PYTEST_ADDOPTS="-o cache_dir=$run_dir/pytest-cache"
python "${FP8_GUARD:-/home/db/tileops-env/bin/npu_guard.py}" run --owner liqianrui/fp8-correctness --wait 600 --timeout 5400 --     python -m pytest "$own_dir" "$repo_root/TileOPs-ascend950/tests/ops/test_fp8_lightning_indexer.py"     --tileops-target builtin --tileops-device npu -q -x --junitxml="$run_dir/correctness.xml"

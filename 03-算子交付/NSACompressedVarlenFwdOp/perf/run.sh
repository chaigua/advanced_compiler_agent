#!/usr/bin/env bash
set -euo pipefail
own_dir=$(cd "$(dirname "$0")" && pwd)
run_dir=${1:-"/home/db/tileops-env/results/nsa-delivery-$(date +%Y%m%d_%H%M%S)"}
source /home/db/tileops-env/activate.sh
export TILEOPS_PHYSICAL_DEVICE="${NSA_PERF_DEVICE:-3}"
python "$own_dir/site_guard.py" run --owner liqianrui/nsa-delivery --wait 600 --timeout 1800 -- python "$own_dir/run.py" --run-dir "$run_dir"

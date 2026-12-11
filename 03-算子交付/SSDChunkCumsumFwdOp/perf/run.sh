#!/usr/bin/env bash
set -euo pipefail
own_dir=$(cd "$(dirname "$0")" && pwd)
run_dir=${1:-"/home/db/tileops-env/results/cumsum-delivery-$(date +%Y%m%d_%H%M%S)"}
source /home/db/tileops-env/activate.sh
python /home/db/tileops-env/bin/npu_guard.py run --owner liqianrui/cumsum-delivery --wait 600 --timeout 1800 -- python "$own_dir/run.py" --run-dir "$run_dir"
python "$own_dir/summarize.py" "$run_dir"

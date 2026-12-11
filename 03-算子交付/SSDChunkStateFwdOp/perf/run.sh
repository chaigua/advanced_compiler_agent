#!/usr/bin/env bash
set -euo pipefail
package_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo_dir="$(cd "$package_dir/../.." && pwd)"
source /home/db/tileops-env/activate.sh
export PYTHONPATH="$repo_dir/TileOPs-ascend950/src:$repo_dir/TileOPs-ascend950"
run_dir="${1:-/tmp/ssd-chunk-state-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$run_dir"
run_dir="$(cd "$run_dir" && pwd)"
cd "$repo_dir/TileOPs-ascend950"
python /home/db/tileops-env/bin/npu_guard.py run \
  --owner liqianrui/ssd-newrepo --wait 600 --timeout 900 -- \
  bash -c 'set -e; for round in 01 02 03; do
    python "$1/perf/benchmark.py" --output "$2/measurement-$round"
  done' _ "$package_dir" "$run_dir"
python "$package_dir/perf/summarize.py" "$run_dir" --output "$run_dir/summary"

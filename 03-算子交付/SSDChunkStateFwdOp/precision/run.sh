#!/usr/bin/env bash
set -euo pipefail
package_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo_dir="$(cd "$package_dir/../.." && pwd)"
source /home/db/tileops-env/activate.sh
export PYTHONPATH="$repo_dir/TileOPs-ascend950/src:$repo_dir/TileOPs-ascend950"
run_dir="${1:-/tmp/ssd-validation-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$run_dir"
run_dir="$(cd "$run_dir" && pwd)"
cd "$repo_dir/TileOPs-ascend950"
python /home/db/tileops-env/bin/npu_guard.py run \
  --owner liqianrui/ssd-validation --wait 600 --timeout 1800 -- \
  bash -c 'set -e
    python -u -c '\''import torch_npu; import tileops.ascend; import pytest; import sys; raise SystemExit(pytest.main(["tests/ops/test_mamba.py", "-k", "ssd_chunk_state", "--tileops-device=npu:0", "-q", "-x", "--junitxml=" + sys.argv[1]]))'\'' "$2/existing.xml"
    python "$1/precision/validate.py" --output "$2/manifest"
  ' _ "$package_dir" "$run_dir"

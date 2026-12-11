#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
cd "$repo/TileOPs-ascend950"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
: "${TILEOPS_NPU_GUARD:?Set the site reservation script path}"
: "${TILEOPS_PHYSICAL_DEVICE:?Select a healthy physical device}"
python "$TILEOPS_NPU_GUARD" run --owner liqianrui/gqa-dense-bwd-tests --wait 600 --timeout 2400 --   python -c 'import tileops.ascend; import pytest,sys; sys.exit(pytest.main(["tests/ops/test_gqa_dense_bwd.py","--tileops-device=npu:0","-q",*sys.argv[1:]]))' "$@"

#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
: "${TILEOPS_NPU_GUARD:?Set the site reservation script path}"
: "${TILEOPS_PHYSICAL_DEVICE:?Select a healthy physical device}"
python "$TILEOPS_NPU_GUARD" run --owner liqianrui/gqa-dense-bwd --wait 600 --timeout 7200 --   python "$here/measure.py" "$@"

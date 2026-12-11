#!/usr/bin/env bash
set -euo pipefail
own_dir=$(cd "$(dirname "$0")" && pwd)
cat "$own_dir/result.json"
exit 2 # GPU comparison was not run; do not report PASS to the shared driver.

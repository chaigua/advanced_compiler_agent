#!/usr/bin/env bash
# 正确性验收：遍历 03-算子交付/<算子>/tests 跑 pytest。
# 用法：bash 04-一键验收/run_correctness.sh [算子名]   # 不给算子名=全部
set -u
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
OPS_DIR="$REPO_ROOT/03-算子交付"
RESULTS_DIR="$REPO_ROOT/05-结果留痕/$(date '+%F')"
mkdir -p "$RESULTS_DIR"

target="${1:-}"

for opdir in "$OPS_DIR"/*/; do
  op=$(basename "$opdir")
  [ "$op" = "_TEMPLATE" ] && continue
  [ -n "$target" ] && [ "$op" != "$target" ] && continue
  if [ ! -d "$opdir/tests" ]; then
    echo "[SKIP] $op 无 tests/ 目录"
    continue
  fi
  echo "== 正确性 $op =="
  mkdir -p "$RESULTS_DIR/$op"
  if python -m pytest "$opdir/tests" -q > "$RESULTS_DIR/$op/correctness.log" 2>&1; then
    echo "[PASS] $op"
  else
    echo "[FAIL] $op（日志：$RESULTS_DIR/$op/correctness.log）"
  fi
done
echo "完成。日志在 $RESULTS_DIR/"

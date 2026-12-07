#!/usr/bin/env bash
# 精度验收：遍历 03-算子交付/<算子>/precision/run.sh（每个算子约定提供此脚本）。
# 用法：bash 04-一键验收/run_precision.sh [算子名]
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
  if [ ! -x "$opdir/precision/run.sh" ]; then
    echo "[SKIP] $op 无 precision/run.sh"
    continue
  fi
  echo "== 精度 $op =="
  mkdir -p "$RESULTS_DIR/$op"
  if bash "$opdir/precision/run.sh" > "$RESULTS_DIR/$op/precision.log" 2>&1; then
    echo "[PASS] $op"
  else
    echo "[FAIL] $op（日志：$RESULTS_DIR/$op/precision.log）"
  fi
done
echo "完成。日志在 $RESULTS_DIR/"

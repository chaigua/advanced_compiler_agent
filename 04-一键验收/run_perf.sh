#!/usr/bin/env bash
# 性能验收：遍历 03-算子交付/<算子>/perf/run.sh（每个算子约定提供此脚本，
# 内部必须实现 ≥3 次取中位数并输出 MFU/MBU 到 perf/result.json）。
# 用法：bash 04-一键验收/run_perf.sh [算子名]
set -u
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
OPS_DIR="$REPO_ROOT/03-算子交付"
RESULTS_DIR="$REPO_ROOT/05-结果留痕/$(date '+%F')"
mkdir -p "$RESULTS_DIR"

target="${1:-}"

if command -v npu-smi >/dev/null 2>&1; then
  echo "== 注意：性能测试会占卡，先确认空闲（npu-smi info）=="
else
  echo "== 警告：本机无 npu-smi，性能复现不可用；可查看 05-结果留痕 冻结数据 =="
fi

for opdir in "$OPS_DIR"/*/; do
  op=$(basename "$opdir")
  [ "$op" = "_TEMPLATE" ] && continue
  [ -n "$target" ] && [ "$op" != "$target" ] && continue
  if [ ! -x "$opdir/perf/run.sh" ]; then
    echo "[SKIP] $op 无 perf/run.sh"
    continue
  fi
  echo "== 性能 $op =="
  mkdir -p "$RESULTS_DIR/$op"
  if bash "$opdir/perf/run.sh" > "$RESULTS_DIR/$op/perf.log" 2>&1; then
    echo "[PASS] $op"
  else
    echo "[FAIL] $op（日志：$RESULTS_DIR/$op/perf.log）"
  fi
done
echo "完成。日志在 $RESULTS_DIR/"

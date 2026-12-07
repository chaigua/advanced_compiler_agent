#!/usr/bin/env bash
# 一键验收：环境自检 → 正确性 → 精度 → 性能 → 生成总表/不达标汇总。
# 用法：bash 04-一键验收/run_all.sh [算子名]    # 不给算子名=全部
set -u
cd "$(dirname "$0")/.." || exit 1

echo "############ 一键验收开始 $(date '+%F %T') ############"

bash 04-一键验收/check_env.sh || { echo "环境自检未通过，终止。"; exit 1; }
bash 04-一键验收/run_correctness.sh "$@"
bash 04-一键验收/run_precision.sh "$@"
bash 04-一键验收/run_perf.sh "$@"
python 04-一键验收/generate_report.py

echo "############ 一键验收结束。报告：01-验收总览/验收总表.md ############"

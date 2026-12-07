#!/usr/bin/env bash
# 环境自检：验收方/团队跑 run_all.sh 之前先跑本脚本。
# 每一项输出 OK / FAIL / SKIP；FAIL 会给出原因。
set -u

pass=0; fail=0; skip=0
ok()   { echo "[OK]   $1"; pass=$((pass+1)); }
bad()  { echo "[FAIL] $1"; fail=$((fail+1)); }
skip() { echo "[SKIP] $1"; skip=$((skip+1)); }

echo "== 环境自检 $(date '+%F %T') =="

# 1. NPU 卡（验收重跑必须；只看结论可跳过）
if command -v npu-smi >/dev/null 2>&1; then
  name=$(npu-smi info -t board -i 0 2>/dev/null | awk -F: '/NPU Name/{gsub(/ /,"",$2); print $2}')
  if [ "$name" = "9579" ]; then ok "NPU 型号 = 9579 (Ascend950PR)"; else bad "NPU 型号 = ${name:-未知}，需要 9579"; fi
else
  skip "无 npu-smi（无卡环境：可看 05-结果留痕 的冻结结论，无法复现跑分）"
fi

# 2. CANN
if [ -d /usr/local/Ascend ]; then
  ver=$(ls /usr/local/Ascend | grep -E '^cann' | head -1)
  ok "CANN 已安装（$ver）"
else
  bad "CANN 未找到：/usr/local/Ascend 不存在"
fi

# 3. Python 包
for mod in torch torch_npu tilelang yaml; do
  if python -c "import $mod" >/dev/null 2>&1; then ok "python 包 $mod"; else bad "python 包 $mod 缺失"; fi
done

# 4. 验收脚本自身
[ -f "04-一键验收/generate_report.py" ] && ok "generate_report.py 存在" || bad "generate_report.py 缺失"

echo "== 结果：OK=$pass FAIL=$fail SKIP=$skip =="
[ "$fail" -eq 0 ] && echo "自检通过，可运行 run_all.sh" || { echo "存在 FAIL 项，请先修复"; exit 1; }

# MinPMaskFwdOp 交付复现

本目录属于独立 worktree /home/db/advanced_compiler_agent-min-p-mask-liqianrui，加载该 worktree 的 TileOPs-ascend950/src，不使用旧仓已安装的算子代码。

## NPU 正确性

```bash
source /home/db/tileops-env/activate.sh
export TILEOPS_PHYSICAL_DEVICE=3
python /home/db/min-p-mask-kda-20261207/harness/npu_guard.py run \
  --owner liqianrui/min-p-check --wait 1200 --timeout 1200 -- \
  python -m pytest /home/db/advanced_compiler_agent-min-p-mask-liqianrui/03-算子交付/MinPMaskFwdOp/tests -q
```

使用前检查设备健康与占用。此处 guard 是站点既有支持 0～3 卡的配置，保留 /run/lock/ascend-npu/device-N.lock 协作锁、进程身份核对与健康检测；当前站点配置允许共享使用，不能视为主机独占。

## 配对性能

```bash
TILEOPS_PHYSICAL_DEVICE=3 \
MINP_NPU_GUARD=/home/db/min-p-mask-kda-20261207/harness/npu_guard.py \
bash /home/db/advanced_compiler_agent-min-p-mask-liqianrui/03-算子交付/MinPMaskFwdOp/perf/run.sh \
  /home/db/min-p-mask-newrepo-NEW/paired
```

输出目录必须不存在。每版三轮，每轮预热三次、采样五次；每次调用前驱逐 1 GiB 缓存。公共 profiler/parser 不修改。站点默认时钟，formal_locked_protocol=false。更换站点时通过 MINP_NPU_GUARD 指定经过核对的站点 guard，不能绕过用卡检查。

将完成的 result.json、samples.jsonl、environment.json、receipt.json 放入 perf/，运行 perf/summarize.py 重新计算中位数与 MFU/MBU；perf/plot.py 使用 matplotlib 生成图表。

## GPU 参考及精度范围

用户要求使用官方 H200 已发布结果，不执行新的 GPU–NPU 正确性/精度对比。perf/h200_reference.json 固定来源 commit 与 XML 哈希；h200_min_p.xml 保存七个对应项的原始 XML 摘录。precision/run.sh 只记录该范围，不执行或伪造 GPU 验证。

## 提交检查

```bash
cd /home/db/advanced_compiler_agent-min-p-mask-liqianrui
python 04-一键验收/check_manifest.py MinPMaskFwdOp
python 04-一键验收/generate_report.py
git diff --check
```

检查 PASS 表示材料字段、目录与基础一致性检查通过；性能结论以 MANIFEST 和报告的实测判定为准。本次仅 push feat/op-MinPMaskFwdOp 分支，不创建 PR。

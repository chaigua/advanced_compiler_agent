# FP8LightningIndexerFwdOp 交付

本交付把已完成优化的完整 C18 接入 `TileOPs-ascend950` 的 Ascend 后端。公开 Op、Manifest、Workload 和 FLOPs 公式沿用新仓。旧版 950 kernel 保存在 `kernel/baseline.py`，用于相同新框架、相同输入的 NPU 基线复测。

## 复现

以下命令使用站点环境 `/home/db/tileops-env`。正确性在健康的 0 卡完成；0 卡 profiling 通道不可用，性能改在健康的 3 卡采集。用户授权范围为 0～3；任务独立配置保留原 guard 的健康检查、逐设备锁和进程身份检查，只扩展设备选择范围。共享配置未修改，证据见 `evidence/device_policy.json`。所有临时结果写到仓库外 `/home/db/`。

```bash
cd /home/db/advanced_compiler_agent-fp8-lightning-indexer-liqianrui
bash 03-算子交付/FP8LightningIndexerFwdOp/tests/run.sh /home/db/fp8-correctness-rerun
FP8_DEVICE=3 FP8_GUARD=/home/db/fp8-lightning-newrepo-20261210/npu_guard.py \
  bash 03-算子交付/FP8LightningIndexerFwdOp/perf/run.sh /home/db/fp8-perf-rerun
python3 03-算子交付/FP8LightningIndexerFwdOp/perf/summarize.py \
  /home/db/fp8-perf-rerun/result.json --out /home/db/fp8-perf-rerun/summary.json
```

每次性能重跑使用新的目录。上述 guard 路径指向本机任务副本，其内容与站点原脚本仅相差配置文件路径；配置及两份脚本哈希见 `evidence/device_policy.json`。`perf/run.sh` 完成后将最终数值写回 `perf/result.json`；原始 profiler、编译缓存等仍保存在外部目录。`tests/run.sh` 验证交付用例与新仓已有算子测试；`--tileops-target builtin --tileops-device npu` 确保选择本次 NPU 实现。

性能测量采用 3 次预热、15 次独立采样、逐用例中位数，计时前刷 1 GiB 缓存。计时使用新仓 FFTS 设备活动区间并集，覆盖公开 Op 的量化、分配初始化和 kernel 设备工作，不包含主机调度空隙。当前为平台默认频率；它不是新仓单独规定的 `ascend950-profiler-locked-v1` 锁频验收。

按用户要求，不执行 GPU–NPU 同输入精度/正确性对比。`precision/result.json` 明确记录该项未运行；`precision/run.sh` 返回 2，避免公共脚本把未运行报告成 PASS。NPU 正确性仍以仓库 reference 验证。

共享 `04-一键验收/run_all.sh` 不负责站点预约，也不传入 Ascend 设备选项；本交付复现使用上面的站点入口。提交材料检查与总表生成沿用原脚本：

```bash
source /home/db/tileops-env/activate.sh
python 04-一键验收/check_manifest.py FP8LightningIndexerFwdOp
python 04-一键验收/generate_report.py
```

## 结果与来源

- `验收报告.md`：结果、公式、H200 参考、瓶颈和下一步。
- `kernel/SOURCE.md`、`kernel/provenance.json`：源码基点、哈希、AST 核对。
- `perf/result.json`：18 个用例、基线/C18 各 15 次原始值和中位数。
- `perf/summary.json`：MFU、MBU、理想模型上界和 H200 逐用例对比。
- `perf/official_h200*`：官方 H200 benchmark、环境和 workload 快照。
- `evidence/`：本次 NPU 验证和测量记录索引。

H200 比较使用官方 TileOPs 2026-12-09 公布的数据；18 个 workload 的 shape、dtype、窗口配置相同，未复放同一随机输入。它是公开性能参考，不代表本次执行了跨 GPU/NPU 精度验收。

历史设备时间另外存放于 `perf/historical_ffts.jsonl` 与 `perf/historical_summary.json`；时间为 2026-12-02，不与本次新仓复测混算。

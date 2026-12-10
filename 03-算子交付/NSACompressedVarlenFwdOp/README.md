# NSACompressedVarlenFwdOp

负责人：liqianrui。分类：other，MFU 目标 >90%。验收结论见 [验收报告](验收报告.md)，目录完整性通过不等于算子验收达标。

## 实现和接口

实际接入文件为 `../../TileOPs-ascend950/src/tileops/kernels/ascend/attention/nsa_compressed_varlen.py`，复用新仓现有 Op、注册、manifest、workload 和 benchmark。`kernel/baseline.py` 是新仓基线源码快照，优化内核及来源见 `kernel/SOURCE.md`。

输出 O 为 `[tokens, heads, dim_v]`，LSE 为 `[tokens, heads]`，均使用输入 dtype；没有闭合压缩块的行输出 O=0、LSE=0。支持范围为新仓已有三个 manifest 配置，offsets 和 chunk_offsets 的内容仍为运行时输入。

## 复现

以下命令在 950PR 站点执行。设备预约器在运行前等待所选设备的共享预约锁（测试和精度默认 0，性能默认 3）；站点策略为 platform-default 时钟、允许已有驻留进程，环境快照保留于性能结果。

```bash
source /home/db/tileops-env/activate.sh
cd /home/db/advanced_compiler_agent-nsa-compressed-varlen-liqianrui
python /home/db/tileops-env/bin/npu_guard.py run --owner liqianrui/nsa-tests --wait 600 --timeout 900 -- python -m pytest 03-算子交付/NSACompressedVarlenFwdOp/tests -q
bash 03-算子交付/NSACompressedVarlenFwdOp/precision/run.sh /tmp/nsa-precision.json
bash 03-算子交付/NSACompressedVarlenFwdOp/perf/run.sh /home/db/tileops-env/results/nsa-new-run
python 03-算子交付/NSACompressedVarlenFwdOp/perf/summarize.py /home/db/tileops-env/results/nsa-new-run
python 04-一键验收/check_manifest.py NSACompressedVarlenFwdOp
python 04-一键验收/generate_report.py
```

`perf/run.sh` 的输出目录必须不存在。精度脚本没有 GPU 张量时仍输出完整 NPU 对照结果，但返回 2，表示 GPU 同输入比对尚未完成。

`perf/summarize.py` 读取真实 profiler 记录并生成三轮汇总。`perf/plot.py` 使用 matplotlib 生成图表；本次在独立临时报表环境运行绘图，未修改 NPU 站点环境。

## GPU 参考补测

`evidence/upstream_gpu.json` 与 `gpu-matched-results.xml` 保存官方 TileOPs nightly 的同 shape、同 dtype、同输出接口性能参考。这些公开记录没有输入/输出张量，不能据此判定同输入精度通过。

在装好 CUDA TileOPs 依赖的 GPU 机器上，使用同一 checkout 执行 `precision/gpu_export.py --help` 获取导出参数；将生成的张量目录复制到 NPU 机器，执行 `precision/run.sh /tmp/nsa-gpu-precision.json --gpu-data <导出目录>`。张量不纳入 Git。

## 数据口径

FLOPs 与 bytes 直接调用新仓 `op.eval_roofline()`。MFU 用 950PR 的 28 Cube、1.65 GHz、每拍每核 8192 FLOP；MBU 使用 1.6 TB/s 参考值及新仓逻辑字节数估算，不是实测 HBM 流量。设备时间来自 CANN FFTS 记录，排除清缓存内核和 host 间隔，运行三轮，每轮预热 3 次并采集 15 次，保留逐次样本、每轮中位数和三轮中位数。性能脚本通过私有临时副本调整站点预约器允许的卡号，不修改全局配置。

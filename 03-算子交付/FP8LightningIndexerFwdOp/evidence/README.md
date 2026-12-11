# 测量证据

- 机器原始采集：`/home/db/fp8-lightning-newrepo-20261210/measurement-02/`。
- `environment.json`：设备预约、软件版本、代码哈希、测量前设备状态。
- `receipt.json`：18 个用例完成及测量后设备状态。
- `../perf/result.json`：每个用例 baseline/C18 的 15 个样本、各次 profiler 摘要和原始路径。
- `../../../05-结果留痕/2026-12-10/FP8LightningIndexerFwdOp/`：32 项回归结果与精简性能结果。

原始 profiler 目录、编译缓存、排查日志保留在仓库外。计时为平台默认频率的站点采样，不宣称锁频验收；MBU 只采用新仓逻辑字节模型。

`wrapper_receipt.json` 记录测量完成后发生的一次 shell 包装层错误及最终结果复制核验；测量回执已完成 18/18，数据未缺失。

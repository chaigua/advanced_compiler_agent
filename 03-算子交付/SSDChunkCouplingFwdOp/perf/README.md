# 性能数据

- 生产报告：`20261203_052906_725766_SSDChunkCouplingFwdOp`（`prof_mode=msprof`，单次）
- 完整逐 case 数据：`perf.json`
- 调优日志：`opt_log.md`（来自 `examples/ssd_chunk_coupling_perf7/perf_opt/`）
- 结构化记录：`perf_records.jsonl`（append-only，含 baseline/final/候选）
- **口径**：T_op = 一次算子调用内全部 launch 的 kernel Task Duration 之和；MFU/MBU 按报告 acceptance。
- **限制**：仓规要求 ≥3 次取中位；本目录为现有最新单次生产报告，未重跑 3 次。`MANIFEST.yaml` 的 `perf.mfu/mbu` 取主 case 的单次值。

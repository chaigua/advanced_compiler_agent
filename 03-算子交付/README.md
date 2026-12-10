# 11 算子交付批次（lvpanhao，2026-12-10）

本目录是 `lvpanhao` 负责的 11 个 Ascend 950PR 算子的验收包，来源是
`tilelang-mlir-ascend-950/examples/TileOPs` 上已经跑过生产报告与 Stage 4 调优的生效实现。

## 1. 总表

| 算子 | 判定 | 主 case 指标 | 说明 |
|---|---|---|---|
| SharedExpertMLPFwdOp | ✅ 直接达标 | MFU 94.6%（512×7168×18432） | 另有 4096 90.3% |
| RoPEFwdOp | ⚠️ 豁免 | MBU 92.0%（b2-2k） | 4 个 case 90.6–92.6%；phi 88.2% |
| PagedKVCacheWriteFwdOp | ⚠️ 豁免 | MBU 130%（prefill） | decode launch 地板；fp8 受精确 clamp |
| SSDChunkCouplingFwdOp | ⚠️ 豁免 | MBU 113%（grouped） | 2p7b 越过装箱下确界 |
| MoEPermuteAlignFwdOp | ⚠️ 豁免 | 时延 15.8–16.6 µs（t4096） | 纯索引/launch 地板 |
| EngramGateConvFwdOp | ⚠️ 豁免 | 8.07 µs（s96） | 管道串行 + launch 地板 |
| EngramGateConvBwdOp | ⚠️ 豁免 | 13.2 µs（s96） | 2-launch 地板；目标差 9% |
| EngramDecodeFwdOp | ⚠️ 豁免 | 8.17 µs（b4） | launch + cache-shift 地板 |
| MLADenseBwdOp | ❌ 未达标 | MFU 51.0%（b2-8k） | 距 AIC 地板 ~6–8%，L0B 容量 |
| MLAVarlenBwdOp | ❌ 未达标 | MFU 46.7%（mixed） | 8x4k +10.8%；mixed 已优于旧地板 |
| ChainSpeculativeSamplingFwdOp | ❌ 未达标 | 139.6 µs（n3） | 逐位一致冻结，locate 前缀地板 ~3× |

> 统计：直接达标 1，豁免达标 7，未达标 3。

## 2. 数据口径与限制（必读）

- **性能是单次生产报告**（msprof），不是仓规要求的 3 次中位；`MANIFEST.yaml` 的
  `perf.mfu/mbu` 取主 case 的单次值，报告 §5 已如实标注。
- **精度对比对象是 PyTorch golden**；本机无 GPU，仓规要求的 GPU-vs-NPU 逐 case 比对
  未做，待有 GPU 的机器补。
- 验收判据按 `02-验收口径`：MFU 达标线 sparse_cv>50% / cv>80% / other>90%；未过线走
  豁免。对本批 5 个访存/时延型算子（RoPE、PagedKV、SSD、MoE、Engram×3），MFU 不是
  适用指标，报告按 MBU/实测地板给出豁免依据。

## 3. TileOPs-ascend950 落点

见 [`LANDING_POINTS.md`](LANDING_POINTS.md)：8/11 在 `TileOPs-ascend950` 有注册（**不等于本次 `perf_opt` 优化版已同步**）；
`MLADenseBwdOp`、`MLAVarlenBwdOp`、`SharedExpertMLPFwdOp` 的落点需要单独移植批次
（该仓 Op/Kernel 基类与 `examples/TileOPs` 独立框架不同，不能直接拷贝）。

## 4. 复核命令

```bash
python 04-一键验收/check_manifest.py <算子名>   # 本批 11 个全部 PASS
python 04-一键验收/generate_report.py            # 重建 01-验收总览
```

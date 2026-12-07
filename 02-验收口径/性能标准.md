# 性能标准

> 性能是唯一按「两条路径」判定的维度：直接达标 / 豁免达标。
> 定义与公式见 [MFU口径.md](MFU口径.md)。

## 1. 判定线

| 算子类别 | MFU 达标线 |
|---|---|
| 稀疏 CV（稀疏卷积类） | **> 50%** |
| CV（卷积类） | **> 80%** |
| 其余（GEMM / Attention / Elementwise / Norm 等） | **> 90%** |

未过线 → 豁免路径：评估分析报告 + 与库上调优算子持平（口径见 [MFU口径.md](MFU口径.md) 第 5 节）。

## 2. 算子类别归属表（逐算子列明）

> 验收方对「该算子属于哪一档」有疑问时按此表核对。随交付持续更新。

| 算子 | 类别（稀疏 CV / CV / 其余） | 达标线 |
|---|---|---|
| _（示例）PagedKVCacheWriteFwdOp_ | 其余 | >90% |
| _（待填）EngramGateConvFwdOp_ | CV（待组长确认） | >80% |

## 3. 数据采集

- MFU + MBU 双统计，3 次取中位数，保留原始值；
- MFU：`benchmarks/ops/bench_*.py` + `benchmarks/ascend/runner.py` / `timing.py`；
- MBU：`benchmarks/ascend/profile_parser.py`（msprof 实测读写字节）+
  `benchmarks/hardware/memory`（950PR 带宽规格）+
  `scripts/validate_roofline_bytes.py`（字节数口径）；
- 结果落位：`03-算子交付/<算子>/perf/`（json/csv + 曲线图），
  摘要字段填进 `MANIFEST.yaml` 的 `perf` 字段。

## 4. 对比基准（豁免路径用）

- 对比对象：TileOPs 库上该算子的 GPU 调优参考实现；
- 持平 = 加速比 ≥ 1.0×（同 shape / 同 dtype / 同输入，3 次中位数）；
- 必标 GPU 型号 / 950PR 双硬件规格与软件版本。

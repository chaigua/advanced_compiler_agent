# Kernel 来源

- 算子：`EngramGateConvFwdOp`
- 生效实现（生产报告实际导入）：`tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/sequence_modeling/engram_gate_conv`

## 快照文件

| 文件 | 来源 | sha256 |
|---|---|---|
| `kernel/sequence_modeling/engram_gate_conv/engram_gate_conv.py` | `TileOPs/tileops/kernels/sequence_modeling/engram_gate_conv/engram_gate_conv.py` | `fcd920d3c0a626a31e6b8119fc1e86ba58a4044f39ecf9473be86079bf1ffb92` |
| `kernel/sequence_modeling/engram_gate_conv/engram_gate_conv_kernel/__init__.py` | `TileOPs/tileops/kernels/sequence_modeling/engram_gate_conv/engram_gate_conv_kernel/__init__.py` | `e9cb813646032b244e6c87909a6873ac8a6afe837b8c86b76c6509d02c52d7e2` |
| `kernel/sequence_modeling/engram_gate_conv/engram_gate_conv_kernel/perf_opt/__init__.py` | `TileOPs/tileops/kernels/sequence_modeling/engram_gate_conv/engram_gate_conv_kernel/perf_opt/__init__.py` | `6c23f0456f5585029ac6bc5b0e83407c86065118ff48e131cc32a41beddec650` |
| `kernel/sequence_modeling/engram_gate_conv/engram_gate_conv_kernel/perf_opt/_engram_gate_conv_fwd_kernel.py` | `TileOPs/tileops/kernels/sequence_modeling/engram_gate_conv/engram_gate_conv_kernel/perf_opt/_engram_gate_conv_fwd_kernel.py` | `3a2c4f5324a46e463a3e92fdda51b732b0fded6adf0cc773d34bdc1b43581638` |

## TileOPs-ascend950 落点

> 本 PR 只交付 `examples/TileOPs` 的生效件快照与验收数据；`TileOPs-ascend950` 中的落点如果是旧实现/独立实现，**未在本 PR 中替换为 perf_opt 版**。

- 状态：**已注册**
- 落点：`TileOPs-ascend950/src/tileops/kernels/ascend/sequence_modeling/gate_conv_fwd.py`（sha256 `3d72926114ce09af…`）
- 说明：已注册：register_kernel_type("EngramGateConvFwdOp", "ascend", ...)。

- 生产报告：`20261203_101050_000063_EngramGateConvFwdOp`
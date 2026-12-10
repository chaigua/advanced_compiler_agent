# Kernel 来源

- 算子：`EngramGateConvBwdOp`
- 生效实现（生产报告实际导入）：`tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/sequence_modeling/engram_gate_conv_bwd`

## 快照文件

| 文件 | 来源 | sha256 |
|---|---|---|
| `kernel/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd.py` | `TileOPs/tileops/kernels/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd.py` | `52bb9bf5eccf26e1b6d5126306ffcb6caf6bb9ecf2d9a53485678de3fdf3bcfd` |
| `kernel/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel/__init__.py` | `TileOPs/tileops/kernels/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel/__init__.py` | `0b591f5ad9e35f220ad0033ea63193fc99eb57457d6af4bc9a2931eb8a5045bc` |
| `kernel/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel/perf_opt/__init__.py` | `TileOPs/tileops/kernels/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel/perf_opt/__init__.py` | `8beb75559fefc8dc04fb1f13c77dde162837cd5f9cbe73fc1917585fb23e2792` |
| `kernel/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel/perf_opt/_engram_gate_conv_bwd_kernel.py` | `TileOPs/tileops/kernels/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel/perf_opt/_engram_gate_conv_bwd_kernel.py` | `65c3133c38ec86ba26db72e90d620c2c4cac8c079b04e1a211fde0b11668ec81` |

## TileOPs-ascend950 落点

> 本 PR 只交付 `examples/TileOPs` 的生效件快照与验收数据；`TileOPs-ascend950` 中的落点如果是旧实现/独立实现，**未在本 PR 中替换为 perf_opt 版**。

- 状态：**已注册**
- 落点：`TileOPs-ascend950/src/tileops/kernels/ascend/sequence_modeling/gate_conv_bwd.py`（sha256 `219b20bea7483b31…`）
- 说明：已注册：register_kernel_type("EngramGateConvBwdOp", "ascend", ...)。

- 生产报告：`20261203_101746_464199_EngramGateConvBwdOp`
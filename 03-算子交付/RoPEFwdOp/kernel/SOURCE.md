# Kernel 来源

- 算子：`RoPEFwdOp`
- 生效实现（生产报告实际导入）：`tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/rope/rope`

## 快照文件

| 文件 | 来源 | sha256 |
|---|---|---|
| `kernel/rope/rope/rope.py` | `TileOPs/tileops/kernels/rope/rope/rope.py` | `d32956c78f90301a51648d6de32101dcf1489fd0524c0aafd5816192004a32e8` |
| `kernel/rope/rope/rope_kernel/__init__.py` | `TileOPs/tileops/kernels/rope/rope/rope_kernel/__init__.py` | `538c17d6efeae2b50584d6433506e42d978d050ae6b5877f4d531b08c8724c37` |
| `kernel/rope/rope/rope_kernel/perf_opt/__init__.py` | `TileOPs/tileops/kernels/rope/rope/rope_kernel/perf_opt/__init__.py` | `3241a3436e39c9353e44b522d710bbc5edaa9d5a1acca52e02fd2bf7837f95cc` |
| `kernel/rope/rope/rope_kernel/perf_opt/_rope_positions_kernel.py` | `TileOPs/tileops/kernels/rope/rope/rope_kernel/perf_opt/_rope_positions_kernel.py` | `9d97a054984161a6ab40645941a459d4a6da23c83640debed8d571ce470adc53` |

## TileOPs-ascend950 落点

> 本 PR 只交付 `examples/TileOPs` 的生效件快照与验收数据；`TileOPs-ascend950` 中的落点如果是旧实现/独立实现，**未在本 PR 中替换为 perf_opt 版**。

- 状态：**已注册**
- 落点：`TileOPs-ascend950/src/tileops/kernels/ascend/rope/rotation.py`（sha256 `e82168f891e6d45d…`）
- 说明：已注册：register_kernel_type("RoPEFwdOp", "ascend", AscendRoPENeoxKernel)；另有 position_ids/staged 变体。

- 生产报告：`20261201_123334_234015_RoPEFwdOp`
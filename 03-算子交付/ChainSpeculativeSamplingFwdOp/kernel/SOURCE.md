# Kernel 来源

- 算子：`ChainSpeculativeSamplingFwdOp`
- 生效实现（生产报告实际导入）：`tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/sampling/chain_speculative_sampling`

## 快照文件

| 文件 | 来源 | sha256 |
|---|---|---|
| `kernel/sampling/chain_speculative_sampling/chain_speculative_sampling.py` | `TileOPs/tileops/kernels/sampling/chain_speculative_sampling/chain_speculative_sampling.py` | `4616d38cb0c22433b52bc8f677390cf930c166fcad3a146cd001bf8872107ebc` |
| `kernel/sampling/chain_speculative_sampling/chain_speculative_sampling_kernel/__init__.py` | `TileOPs/tileops/kernels/sampling/chain_speculative_sampling/chain_speculative_sampling_kernel/__init__.py` | `18c9c151928ae9d1e54f6201eeb77cd01f1cc29d7183bdc52d8905c68274430e` |
| `kernel/sampling/chain_speculative_sampling/chain_speculative_sampling_kernel/perf_opt/__init__.py` | `TileOPs/tileops/kernels/sampling/chain_speculative_sampling/chain_speculative_sampling_kernel/perf_opt/__init__.py` | `98353c06ef446ffc261d140ae21ab2f717dcda779fb7fde7fc460fef9830e854` |
| `kernel/sampling/chain_speculative_sampling/chain_speculative_sampling_kernel/perf_opt/ChainSpeculativeSamplingFwdOp.py` | `TileOPs/tileops/kernels/sampling/chain_speculative_sampling/chain_speculative_sampling_kernel/perf_opt/ChainSpeculativeSamplingFwdOp.py` | `b64bf3b94e6aaa3cd3f74d517660b550e05c8f288d742ebb2c3b47e527506690` |
| `kernel/sampling/chain_speculative_sampling/chain_speculative_sampling_kernel/perf_opt/_chain_speculative_sampling_kernel.py` | `TileOPs/tileops/kernels/sampling/chain_speculative_sampling/chain_speculative_sampling_kernel/perf_opt/_chain_speculative_sampling_kernel.py` | `bbec83143c4596dd5e27a53843fd581df160df13e0f4139e41e0e8b202eb3d6f` |

## TileOPs-ascend950 落点

> 本 PR 只交付 `examples/TileOPs` 的生效件快照与验收数据；`TileOPs-ascend950` 中的落点如果是旧实现/独立实现，**未在本 PR 中替换为 perf_opt 版**。

- 状态：**已注册**
- 落点：`TileOPs-ascend950/src/tileops/kernels/ascend/sampling/draws.py`（sha256 `b077d59d77d9aae7…`）
- 说明：已注册：register_kernel_type("ChainSpeculativeSamplingFwdOp", "ascend", AscendChainSpeculativeSamplingKernel)。

- 生产报告：`20261203_052641_339231_ChainSpeculativeSamplingFwdOp`
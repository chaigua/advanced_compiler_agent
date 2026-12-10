# Kernel 来源

- 算子：`SharedExpertMLPFwdOp`
- 生效实现（生产报告实际导入）：`tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/moe/shared_expert_mlp`

## 快照文件

| 文件 | 来源 | sha256 |
|---|---|---|
| `kernel/moe/shared_expert_mlp/shared_expert_mlp.py` | `TileOPs/tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp.py` | `fd3dbf3bf7d09d7cb0450a1de4732bb19a38291cd7d7344d2fe6cda682fc05ec` |
| `kernel/moe/shared_expert_mlp/_shared_expert_mlp_fwd_kernels.py` | `TileOPs/tileops/kernels/moe/shared_expert_mlp/_shared_expert_mlp_fwd_kernels.py` | `1ecff5fb0644b6501a6dfd37097d8a1d5cb6333804177f4b98fefb5fcfb78662` |
| `kernel/moe/shared_expert_mlp/shared_expert_mlp_kernel/__init__.py` | `TileOPs/tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp_kernel/__init__.py` | `268387ad0ad639692172e05ae7dcb4d75b7f60df70f695fc09b18214cad99d65` |
| `kernel/moe/shared_expert_mlp/shared_expert_mlp_kernel/_gemm_basic_kernel.py` | `TileOPs/tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp_kernel/_gemm_basic_kernel.py` | `aa7f3a707fd6ac8cb78462403f16e28975cfecba905a9003a18ea65dd8b898dc` |
| `kernel/moe/shared_expert_mlp/shared_expert_mlp_kernel/_silu_mul_fused_kernel.py` | `TileOPs/tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp_kernel/_silu_mul_fused_kernel.py` | `7941ba21fe4b33603fd75e0f42c69acb907daa61b448fe6262a06b5f8ba5af0c` |
| `kernel/moe/shared_expert_mlp/shared_expert_mlp_kernel/splitk_reduce_kernel.py` | `TileOPs/tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp_kernel/splitk_reduce_kernel.py` | `6b2582d4857e760f54ab98f35cb40dc46008a668ececc1fd730c0e9c898732ed` |
| `kernel/moe/shared_expert_mlp/shared_expert_mlp_kernel/perf_opt/__init__.py` | `TileOPs/tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp_kernel/perf_opt/__init__.py` | `a4a2d36ea2f14ea4711b5db46eaf28e36f952618d1d7f958ec4988a42ca2fd9b` |
| `kernel/moe/shared_expert_mlp/shared_expert_mlp_kernel/perf_opt/SharedExpertMLPFwdOp.py` | `TileOPs/tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp_kernel/perf_opt/SharedExpertMLPFwdOp.py` | `547ff73b151d7336982122dc87410eb6fa56f21b435fbb460fcfe1c960e9d02e` |

## TileOPs-ascend950 落点

> 本 PR 只交付 `examples/TileOPs` 的生效件快照与验收数据；`TileOPs-ascend950` 中的落点如果是旧实现/独立实现，**未在本 PR 中替换为 perf_opt 版**。

- 状态：**Op 已有，ascend kernel 缺失**
- 已有：`TileOPs-ascend950/src/tileops/ops/moe/shared_expert_mlp.py`
- 说明：TileOPs-ascend950 已有 Op 与 GPU kernel（src/tileops/kernels/moe/shared_expert_mlp.py），但 kernels/ascend/moe/ 下缺 ascend kernel；该仓落点需单独移植。

- 生产报告：`20261130_065220_980157_SharedExpertMLPFwdOp`
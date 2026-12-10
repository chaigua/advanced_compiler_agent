# TileOPs-ascend950 落点状态（11 个算子）

| 算子 | 落点状态 | TileOPs-ascend950 路径 |
|---|---|---|
| MLADenseBwdOp | ❌ 未落点 | `-` |
| MLAVarlenBwdOp | ❌ 未落点 | `-` |
| SharedExpertMLPFwdOp | ⚠️ Op 已有 / ascend kernel 缺 | `src/tileops/ops/moe/shared_expert_mlp.py` |
| RoPEFwdOp | ✅ 已注册 | `src/tileops/kernels/ascend/rope/rotation.py` |
| PagedKVCacheWriteFwdOp | ✅ 已注册 | `src/tileops/kernels/ascend/attention/paged_cache_write.py` |
| SSDChunkCouplingFwdOp | ✅ 已注册 | `src/tileops/kernels/ascend/mamba/chunks.py` |
| MoEPermuteAlignFwdOp | ✅ 已注册 | `src/tileops/kernels/ascend/moe/permute_align.py` |
| ChainSpeculativeSamplingFwdOp | ✅ 已注册 | `src/tileops/kernels/ascend/sampling/draws.py` |
| EngramGateConvFwdOp | ✅ 已注册 | `src/tileops/kernels/ascend/sequence_modeling/gate_conv_fwd.py` |
| EngramGateConvBwdOp | ✅ 已注册 | `src/tileops/kernels/ascend/sequence_modeling/gate_conv_bwd.py` |
| EngramDecodeFwdOp | ✅ 已注册 | `src/tileops/kernels/ascend/sequence_modeling/decode.py` |

> **注意**：下表的「已注册」只表示 `TileOPs-ascend950` 里存在该算子的 ascend 实现，**不等于本次 `perf_opt` 优化版已同步**；把本次生效件同步进该仓是单独的移植 + 真机验证批次。
>
> 8/11 已在 `TileOPs-ascend950` 注册；`MLADenseBwdOp`、`MLAVarlenBwdOp`、`SharedExpertMLPFwdOp` 的落点需要单独的移植批次（该仓 Op/Kernel 基类与 `examples/TileOPs` 独立框架不同，不能直接拷贝）。

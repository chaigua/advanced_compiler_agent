# Kernel 来源

- 算子：`MLADenseBwdOp`
- 生效实现（生产报告实际导入）：`tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/attention/mla_dense_bwd`

## 快照文件

| 文件 | 来源 | sha256 |
|---|---|---|
| `kernel/attention/mla_dense_bwd/mla_dense_bwd.py` | `TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd.py` | `4740ddf614ad1da8e7bef758164ac9d6c8b3a02d9a8e76f3de49e155035e7693` |
| `kernel/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/__init__.py` | `TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/__init__.py` | `92405e43b86ffc1d39e5878d32a29cdfdb032e60d05745823c7e66b7d05d142b` |
| `kernel/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py` | `TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py` | `604a54de850f15e30b8316453a13764ed32726b73ba57e3a4ca0e90eb0e15901` |
| `kernel/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_delta_kernel.py` | `TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_delta_kernel.py` | `c5d68c5ba21da5b2178b90747d49f447e116f47cd5c2c39ef1c054bc495eeeec` |
| `kernel/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_dq_land_kernel.py` | `TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_dq_land_kernel.py` | `1060c4e5ba3166370a220cbef7c0f8f85f0e8f8935e75212b7e76f7040ea8b4e` |
| `kernel/attention/mla_dense_bwd/mla_dense_bwd_kernel/__init__.py` | `TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/__init__.py` | `c5134e96d126ec349016f4eb71ba4cbde4bdddbc5fc452ae0c6b3b6eba51ca37` |

## TileOPs-ascend950 落点

> 本 PR 只交付 `examples/TileOPs` 的生效件快照与验收数据；`TileOPs-ascend950` 中的落点如果是旧实现/独立实现，**未在本 PR 中替换为 perf_opt 版**。

- 状态：**未落点（待单独集成）**
- 说明：TileOPs-ascend950 目前只有 MLA 前向（MLADecode/MLAPaged/MLAVarlenFwd），没有 MLADenseBwd 的 spec/Op/kernel；该仓落点需单独移植（Op/Kernel 基类与独立 examples 框架不同，不能直接拷）。

- 生产报告：`20261201_035414_450141_MLADenseBwdOp`
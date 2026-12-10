# Kernel 来源

- 算子：`MoEPermuteAlignFwdOp`
- 生效实现（生产报告实际导入）：`tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/moe/moe_permute_align`

## 快照文件

| 文件 | 来源 | sha256 |
|---|---|---|
| `kernel/moe/moe_permute_align/moe_permute_align.py` | `TileOPs/tileops/kernels/moe/moe_permute_align/moe_permute_align.py` | `2fcf2d62bcf69d9cba294e6d3a1f255a20ad17ec7822287b9674f046785db425` |
| `kernel/moe/moe_permute_align/moe_permute_align_kernel/__init__.py` | `TileOPs/tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel/__init__.py` | `af8a0bafaca1ba7ca00d12477a178ef612ac4098e5c7c4cdb5e57b8113fff2ac` |
| `kernel/moe/moe_permute_align/moe_permute_align_kernel/perf_opt/__init__.py` | `TileOPs/tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel/perf_opt/__init__.py` | `bdade22e210d24768d282e0997538da0408fb52e491fb16b0d901fa54b0fe52c` |
| `kernel/moe/moe_permute_align/moe_permute_align_kernel/perf_opt/moe_permute_align.py` | `TileOPs/tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel/perf_opt/moe_permute_align.py` | `2f2e6ff7bfbe35aa6e8f4185e28846da3c111c7bc35fcd3c1b6e7c004f6261d4` |
| `kernel/moe/moe_permute_align/moe_permute_align_kernel/perf_opt/_make_align_kernel.py` | `TileOPs/tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel/perf_opt/_make_align_kernel.py` | `d381b50a3d4339595a4a06f0dc93b9728afa9819bd01f05a63f75917b47a41b3` |
| `kernel/moe/moe_permute_align/moe_permute_align_kernel/perf_opt/_make_scatter_kernel.py` | `TileOPs/tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel/perf_opt/_make_scatter_kernel.py` | `62aaf92796c15d538cf96cb57a2fdb6c2967dcca085981de257b3c24e25286b5` |
| `kernel/moe/moe_permute_align/moe_permute_align_kernel/perf_opt/_make_small_batch_kernel.py` | `TileOPs/tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel/perf_opt/_make_small_batch_kernel.py` | `8f0c28ff29459807382423e04be28ac5230fc846c287b56e07afc8f1cde1a617` |

## TileOPs-ascend950 落点

> 本 PR 只交付 `examples/TileOPs` 的生效件快照与验收数据；`TileOPs-ascend950` 中的落点如果是旧实现/独立实现，**未在本 PR 中替换为 perf_opt 版**。

- 状态：**已注册**
- 落点：`TileOPs-ascend950/src/tileops/kernels/ascend/moe/permute_align.py`（sha256 `fed56f25219932e2…`）
- 说明：已注册：register_kernel_type("MoEPermuteAlignFwdOp", "ascend", AscendMoEPermuteAlignKernel)。

- 生产报告：`20261204_120106_568333_MoEPermuteAlignFwdOp`
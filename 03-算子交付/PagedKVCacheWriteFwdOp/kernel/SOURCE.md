# Kernel 来源

- 算子：`PagedKVCacheWriteFwdOp`
- 生效实现（生产报告实际导入）：`tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/attention/paged_cache_write`

## 快照文件

| 文件 | 来源 | sha256 |
|---|---|---|
| `kernel/attention/paged_cache_write/paged_cache_write.py` | `TileOPs/tileops/kernels/attention/paged_cache_write/paged_cache_write.py` | `c78a6f914e485306cec6969bbccb293a2bed48448b5a95c59f546d2514fbc461` |
| `kernel/attention/paged_cache_write/paged_cache_write_kernel/__init__.py` | `TileOPs/tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/__init__.py` | `8c0ec69e2c9e0d08f1c64687c44e618456d906be750e63e10813081327ff2cb8` |
| `kernel/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/__init__.py` | `TileOPs/tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/__init__.py` | `17192f388e7765c1f089d76510b6b7c9a81fa09d14968247fe1eaf59d5c1a51f` |
| `kernel/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py` | `TileOPs/tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py` | `c68e86f01dee3efe216184313392d442452c8709500520fee06fe0ca8b42f705` |

## TileOPs-ascend950 落点

> 本 PR 只交付 `examples/TileOPs` 的生效件快照与验收数据；`TileOPs-ascend950` 中的落点如果是旧实现/独立实现，**未在本 PR 中替换为 perf_opt 版**。

- 状态：**已注册**
- 落点：`TileOPs-ascend950/src/tileops/kernels/ascend/attention/paged_cache_write.py`（sha256 `35df457f44d1492d…`）
- 说明：已注册：register_kernel_type("PagedKVCacheWriteFwdOp", "ascend", AscendPagedKVCacheWriteKernel)。

- 生产报告：`20261203_090318_473756_PagedKVCacheWriteFwdOp`
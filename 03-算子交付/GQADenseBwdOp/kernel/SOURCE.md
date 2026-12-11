# GQADenseBwdOp 源码

- 当前实现提交：`d087f67fab78cf3278dde26f7d66d47cc6197a6a`。
- 迁移基线：`7431a58ecb83f3101344b8627e7d99bb70cca160`，GPU 公共契约来自该提交的 `TileOPs/` 快照。
- C75 来源：团队旧仓 `63f6e51221fc70100f1726e2db0f5d7829581431` 的 `examples/TileOPs/tileops/kernels/attention/gqa_dense_bwd/gqa_dense_bwd_kernel/perf_opt/_gqa_dense_bwd_kernel.py`。
- 当前三个快照与运行源码的 SHA-256 见 `source_hashes.json`；内核主体与来源的 AST 相同。

实际运行路径位于仓库的 `TileOPs-ascend950/`：

| 文件 | 用途 |
|---|---|
| `src/tileops/ops/attention/gqa/dense_bwd.py` | 公共 Op、参数和 KernelInterface 调用 |
| `src/tileops/kernels/ascend/attention/gqa_dense_bwd.py` | Ascend 实现注册及 C75/通用路径选择 |
| `src/tileops/kernels/ascend/attention/gqa_dense_bwd_impl.py` | TileLang 内核主体 |
| `src/tileops/kernels/attention/call_spec.py` | 独立的自然对数 LSE backward 接口 |
| `src/tileops/manifest/spec/attention.yaml` | 公共签名、16 个正式用例、Roofline 公式 |
| `workloads/attention/gqa/dense_bwd.py` | 输入、FP32 数学参考、统一数值规则 |
| `tests/ops/test_gqa_dense_bwd.py` | 正确性及边界路径 |
| `benchmarks/ops/bench_gqa_dense_bwd.py` | 与现有 GQABwdOp 的同输入 NPU 对照 |

复现须检出完整实现提交，并在其 `TileOPs-ascend950` 环境运行；本目录快照用于审阅与追溯。

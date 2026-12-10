# 源码来源

- 新仓基点：`7431a58ecb83f3101344b8627e7d99bb70cca160`。
- 新仓 baseline：`TileOPs-ascend950/src/tileops/kernels/ascend/attention/nsa_compressed_varlen.py`，快照 `baseline.py`，SHA256 `c66874b233eab7df2fe63ac0e1710e2818b62360703d3a174892e9cc91373f2f`。
- 950 优化迁移源：旧团队仓库提交 `278f336484daf4834577d7a20ca9072e90ef060e`，路径 `examples/TileOPs/tileops/kernels/attention/nsa_compressed_varlen/nsa_compressed_varlen_kernel/perf_opt/_nsa_compressed_varlen_fwd_kernel.py`。
- 本次内核提交：`737e24fdea148b4584165ceb254ce7ffafc49343`。
- 实际接入路径：`TileOPs-ascend950/src/tileops/kernels/ascend/attention/nsa_compressed_varlen.py`，快照 `optimized.py`，SHA256 `9671dfd420a07998e11e8741c67d952518325c3bd6349678e85083e46e77224f`。
- GPU 同接口参考源码：TileOPs `87f8e3083a45ade99362a95e4112e4a9c12e2421`；nightly 快照 `7ac2221dc62d0fc3fc57202f3d10f1b1c738d662`，来源见 `../evidence/upstream_gpu.json`。

`baseline.py` 保持原始文件字节；测量时仅在动态加载副本中省略最后的注册语句，避免替换已接入的优化版本。`optimized.py` 是交付快照，公开 Op 实际导入源码树中的文件。

本次针对新仓输出契约修改 LSE 写回布局、dtype 和空行数值，具体设计和验证见 `../perf_opt/opt_log.md`。

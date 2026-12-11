# 源码来源

- MANIFEST 的 `source_commit` 指向团队仓基点内的 GPU 参考源码 `TileOPs/src/tileops/_kernels/attention/fp8_lightning_indexer.py`；`gpu_benchmark_source_commit` 单列官方 H200 性能快照对应的上游版本。
- 团队仓基点：`xiaolv-667/advanced_compiler_agent@7431a58ecb83f3101344b8627e7d99bb70cca160`。
- 已验证的 950 实现来源：旧团队仓 `55b2cf106533b95ba1d8bf8c82426415a918196d`；原目录为 `examples/TileOPs/tileops/kernels/attention_indexing/fp8_lightning_indexer/fp8_lightning_indexer_kernel/`。
- `baseline.py` 来自原目录 `_fp8_lightning_indexer_950.py`，作为原始 950 实现的复测对象。
- `optimized.py` 来自原目录 `perf_opt/_fp8_lightning_indexer_950.py`，保留完整 C18；它是本分支 `TileOPs-ascend950/src/tileops/kernels/ascend/attention/fp8_lightning_indexer.py` 的逐字节快照。
- 两个版本仅适配新仓 Kernel/CallSpec 构造接口；C18 增加 Ascend 后端注册。所有 kernel 工厂与 forward 的 AST 均与来源相同，哈希和检查结果见 `provenance.json`。
- 新仓基点已有公开 Op、Manifest、Workload、测试和 benchmark 数据定义，但没有此算子的 Ascend kernel。因此 baseline 是旧版 950 源码在新框架中的复测，不标为新仓原生 NPU baseline。

H200 参考来自官方 TileOPs-nightly：快照 `29dd6aee1a1c925b2345e80f738db2555f8ea984`，TileOPs 源码 `34d165d82822d370f329b82c41bd3d33e7bf10cb`。18 个 workload 定义与本仓一致；冻结的 manifest、原始 XML 属性和环境信息见 `../perf/official_h200*`。

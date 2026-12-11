# SSDChunkStateFwdOp 源码记录

- 生效源码 commit：`02b322daf1850bd833c6fe5583bbf47c5aa7f494`。
- 新仓 baseline：`7431a58ecb83f3101344b8627e7d99bb70cca160` 中的 `TileOPs-ascend950/src/tileops/kernels/ascend/mamba/chunks.py`。本目录 `baseline.py` 提取其 SSD 类及两个依赖工厂，供性能对照使用。
- 融合内核来源：[旧团队仓提交 b4dafe75](https://github.com/Op-Development/tilelang-ascend-npu-ops/commit/b4dafe75c2849003d5f0778d5add8f435b8062c5)，文件 `examples/TileOPs/tileops/kernels/mamba/ssd_chunk_state/ssd_chunk_state_kernel/perf_opt/_ssd_chunk_state_fwd_kernel.py` 的 `_build_m128`。
- GPU 参考：[TileOPs 34d165d8](https://github.com/tile-ai/TileOPs/commit/34d165d82822d370f329b82c41bd3d33e7bf10cb)，对应官方 H200 公布结果。
- 接入沿用现有 Op、后端注册、manifest 与 benchmark 用例。在 SSD 后端类中选择融合路径，保留其他形状的通用路径；输出仍为 FP32 `[B, C, H, P, N]`。
- `tests/test_ssd_chunk_state.py` 提取新仓 `tests/ops/test_mamba.py` 已有 SSD 用例；已有 7 项用例已运行通过；正式 manifest 用例的三次验证见 `../precision/result.json`。

下列快照与上述生效源码逐字节一致：

| 生效文件 | SHA256 |
|---|---|
| `TileOPs-ascend950/src/tileops/kernels/ascend/mamba/chunks.py` | `c5c88c693812f712ed41742a38c4c313b8970b7f3ef6a15ebd6d2883aea0f56b` |
| `TileOPs-ascend950/src/tileops/kernels/ascend/mamba/ssd_chunk_state.py` | `773fdd66eb3c64a141afa4c6e22fac60f6f637c6cc81dcb0114d1d8bb4cc7d8b` |

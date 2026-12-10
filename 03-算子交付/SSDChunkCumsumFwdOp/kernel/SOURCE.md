# 源码来源

- 生效源码提交：`d617c29ae9517c86c65c038794adf5ab2ed66013`，仓库 `advanced_compiler_agent`。
- 优化来源：`Op-Development/tilelang-ascend-npu-ops@408d28eda21195fe2123553392826c7652a9ecc7`，文件 `examples/TileOPs/tileops/kernels/mamba/ssd_chunk_cumsum/ssd_chunk_cumsum_kernel/perf_opt/_ssd_chunk_cumsum_fwd_kernel.py`。
- NPU 基线：`advanced_compiler_agent@7431a58ecb83f3101344b8627e7d99bb70cca160:TileOPs-ascend950/src/tileops/kernels/ascend/mamba/scans.py` 中 `_cumsum`；`baseline.py` 抽取该工厂、原包装类及依赖，AST 核对一致。基线在计时前绑定到独立的现有 Op 实例，两版本均从完整 Op 入口测量。
- GPU 发布实现：`tile-ai/TileOPs@34d165d82822d370f329b82c41bd3d33e7bf10cb`，对应官方 snapshot `29dd6aee1a1c925b2345e80f738db2555f8ea984`；其参数 `chunk_size` 与本站 `chunk_len` 同义。
- `ssd_chunk_cumsum.py`、`scans.py` 是本次实际生效文件的逐字节快照。运行入口从本 checkout 的 `TileOPs-ascend950/src` 导入，不从快照目录注册第二份算子。
- 必要接口适配：沿用现有 CallSpec 和 Kernel 包装层；将通用路径 padded 输出裁剪为 `[B,H,S/Q,Q]`，保留 FP32 前缀和与原输出 dtype。其他扫描算子的函数和类经 AST 核对不变。
- 迁移源、基线和交付快照 SHA256 见 [source.json](../evidence/source.json)。

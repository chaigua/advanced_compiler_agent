# 源码来源

- 新仓基线：xiaolv-667/advanced_compiler_agent@7431a58ecb83f3101344b8627e7d99bb70cca160，TileOPs-ascend950/src/tileops/kernels/ascend/sampling/min_p.py。baseline.py 是该文件的完整快照；加载时只略去末尾注册调用，避免替换当前后端注册。
- 优化计算来源：旧 MinP 分支提交 0f1f14771c1de4f61192efff8de1e9463ebbb890，examples/TileOPs/tileops/kernels/sampling/min_p_mask/min_p_mask_kernel/perf_opt/_min_p_mask_fwd_kernel.py，SHA256 `f517db45b8ae13644d3810d5af9bf1abc91c061c361e83799828bbcf096bcc97`。
- 新仓实现提交：`b502eca2fce6b63ddfe3a21d894c08ffc003c1d1`。生效内核 SHA256 `c3303e154da35ce3d1b43eed98981655ce6a4fd0cbf24b8340227f69bce263fc`，kernel/min_p.py 为完整快照。
- 接口适配：保留原 MinPMaskImplementation 和 15 个顶层函数（含 build），由 AscendMinPMaskKernel 接受 SamplingCall，委托执行，再调用新仓 register_kernel_type 注册。输入、输出、边界契约沿用新仓。
- GPU 参考：TileOPs 官方 H200 nightly，对应源码提交 `34d165d82822d370f329b82c41bd3d33e7bf10cb`；这是公开性能参考，不代表重新执行了 GPU–NPU 精度验证。
- 不使用 submodule。源码 AST 核对见 ../evidence/source_verification.json。

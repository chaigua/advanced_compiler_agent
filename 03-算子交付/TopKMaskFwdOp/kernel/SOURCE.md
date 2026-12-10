# kernel 来源

- 任务目录：`examples/top_k_mask_opt_r7/`
- 交付件：`perf_opt/TopKMaskFwdOp.py`
- sha256：`7987d1795b17941d8ab51fdaadde2d78048d4bcbf9f77f5ff63f9fe7f76e2075`
- 迁移目标：`TileOPs-ascend950/src/tileops/kernels/ascend/`（W4，未执行）
- kernel_commit：PROVISIONAL（W4 完成后回填）
- 说明：官方 9 例已测；wrapper 重编译已修（82 ms -> 0.29 ms）

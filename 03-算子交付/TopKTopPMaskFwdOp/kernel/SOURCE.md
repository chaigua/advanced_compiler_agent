# kernel 来源

- 任务目录：`examples/top_k_top_p_mask_opt_r5/`
- 交付件：`perf_opt/TopKTopPMaskFwdOp.py`
- sha256：`8056f1ec88689a063a4223c6ab7fadfc0d7d60d75ab56cd1e714920b94319854`
- 迁移目标：`TileOPs-ascend950/src/tileops/kernels/ascend/`（W4，未执行）
- kernel_commit：PROVISIONAL（W4 完成后回填）
- 说明：W-walk 指令流 69-74%，发射率 1.25 instr/cycle

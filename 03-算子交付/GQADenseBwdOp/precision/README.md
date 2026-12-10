# 数值验证范围

NPU 输出与 FP32 数学参考的校验由 `tests/` 和共用 Workload 执行，包含输出结构、shape、dtype、逐元素误差、零梯度控制及空行语义。

本交付不包含 GPU–NPU 同输入精度实验。`MANIFEST.yaml` 的 `precision.pass=false`、空阈值和空最差值表示该项未采集；NPU 参考正确性结果独立记录在 `tests/correctness.json`。官方 H200 文件仅用于性能参考，不作为跨设备精度证据。

# SSDChunkStateFwdOp 优化说明

新仓 baseline 将输入加权、B 矩阵布局转换和状态矩阵乘分别执行。优化版在六个正式用例对应的形状上采用融合 Cube–Vector 内核，输出保持 `[B, C, H, P, N]`、FP32。

- Vector 计算权重、应用序列掩码并直接生成矩阵乘所需布局，减少中间张量写回和独立布局转换。
- 按实际 Cube 核数均分连续 head 对，在同一 chunk 内复用 B 矩阵。
- head 数不超过 96 时批量加载 dt/dA 元数据并保留在 UB。
- 通过双缓冲组织数据搬运、Vector 处理、Cube 计算与输出写回。
- X 采用 `NOTALLOC_KEEP`，矩阵乘与写回使用配对的 `unit_flag_ctrl=3`。

特殊形状以外继续使用新仓原有通用实现。性能对照采用相同 manifest 用例和相同输入，原始样本及计时方式见 `../perf/result.json`。已有 7 项测试及六个正式用例的三次 NPU 数值验证均通过；GPU–NPU 对跑未执行。

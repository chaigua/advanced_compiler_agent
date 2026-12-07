# 精度标准

> 精度**不豁免**：任何情况下（含豁免路径）都必须合格。

## 判定条件

与 GPU 参考输出逐 case 比对，误差 ≤ 阈值。度量方式按算子类型二选一：

| 度量 | 适用 | 判定 |
|---|---|---|
| 相对误差（relative error） | 数值型输出（GEMM、Elementwise、Norm 等） | max ≤ `【待定】` |
| 余弦相似度（cosine similarity） | 语义型输出（Attention 得分、logits 等） | min ≥ `【待定】` |

> 阈值逐算子填写在 `MANIFEST.yaml` 的 `precision.threshold` 字段，未填写的按「待定」处理，不得判 ✅。

## 证据要求

- `03-算子交付/<算子>/precision/`：比对脚本 + 结果 JSON（逐 case 误差值）；
- 比对条件：同输入（固定随机种子）、同 dtype（fp16/bf16/fp8 对齐）；
- 结果 JSON 存 3 次运行，取最差一次作判定（精度不取中位数，取最差）。

## 参考口径（待各算子最终确认）

- 常见经验值：相对误差 ≤ 1e-2（fp16）、≤ 1e-3（bf16/fp32 路径）；cos-sim ≥ 0.99。
- 每算子的最终阈值由算子负责人与组长确认后填进 MANIFEST。

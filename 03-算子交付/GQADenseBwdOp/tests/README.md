# 正确性复现

在准备好的 Ascend 950 环境中，设置 `TILEOPS_NPU_GUARD` 和 `TILEOPS_PHYSICAL_DEVICE`，运行：

```bash
bash 03-算子交付/GQADenseBwdOp/tests/run.sh --junitxml=/absolute/output/correctness.xml
```

16 个 Manifest 用例覆盖 GQA/MHA、S=512/2048、FP16/BF16；4 个边界用例覆盖 S=73、D=24/64、非因果、滑动窗口、softcap、自定义 scale、LSE=-inf。每个参考检查包含 do=0 控制。输入、FP32 参考和误差策略均来自 `workloads/attention/gqa/dense_bwd.py`。

当前结果：20/20 通过。最大绝对误差是诊断值；通过条件为逐元素 `abs(error) <= atol + rtol * abs(reference)`，不将最大绝对误差单独与 atol 比较。

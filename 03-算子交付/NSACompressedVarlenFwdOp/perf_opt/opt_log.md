# NSA 迁移与优化记录

## 复用实现

从原团队仓库的 NSA 优化提交 `278f336484daf4834577d7a20ca9072e90ef060e` 复用已验证的 950PR kernel。当前新仓已有接入，本次替换同一 Ascend kernel 文件，保持现有公开 Op、manifest 和 workload。

- 将 8 个 token 与 32 个 query head 合并成一个计算块，增加 Cube 运算规模，复用同一压缩 K/V。
- Q 分成 4 个子块，使用两组 L0B 缓冲并安排 Cube–Vector 流水，减少搬运与计算的串行等待。
- 两请求用例使用独立的任务分配，改善不同序列长度下的负载。
- 长请求保留在线 softmax 的分块回退，不将 offsets 的运行时内容写死。

## 新仓适配与修复

原优化源的 LSE 是 FP32、head-major，空行是负无穷；新仓接口要求输入 dtype、token-major、空行是零。已在内核写回位置适配，不添加独立转换 kernel。保持 strided 输入处理、输入检查和原有支持范围。补齐 TVM tirx 导入，修正空行 LSE。

## 验证

新仓 NSA 专项 7 项测试通过；本交付 13 项用例覆盖常规输入、全零 Q、非连续输入、无效压缩块填 NaN，以及长请求和空请求。三正式用例各运行 3 次，对新仓 PyTorch 参考进行精度记录。

## 性能证据

基线是新仓基点的原始实现，不采用旧优化报告中的历史基线。使用相同 workload、dtype、种子、清缓存方式和计时器测量 baseline 与优化版。最终数值见 `../perf/result.json` 与验收报告。

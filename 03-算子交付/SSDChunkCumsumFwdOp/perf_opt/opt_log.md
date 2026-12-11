# SSDChunkCumsumFwdOp 优化与迁移记录

## 保留的实现

1. 融合 bias、softplus、clamp、dt*A 与 FP32 前缀和，减少中间张量搬运。
2. 使用 16/32-head SIMD 映射、A/bias 参数复用和两阶段流水；输出采用既有 L2 分配策略。
3. 最大用例将 32-head 完整 tile 计作两个工作单位，16-head 尾部计作一个单位；56 核下最重任务由 24 个单位降到 23 个。
4. 提前准备四组相互独立的数据，再按原顺序执行携带 carry 的扫描，减少相关指令等待；维持 FTZ_FALSE 和 FP32 数值路径。

## 历史筛选证据

2026-12-07 的第二轮测量比较了 35 个命名版本。核块数、head tile 宽度、整行搬运、UB padding、额外缓冲和指令展开等方向未发现稳定超过约 2% 的进一步收益。该结论只针对已测方向，不是全局最优证明。

历史原始记录：`/home/db/ssd-chunk-cumsum-kda-20261207/round2-screens.csv`、`round2-decisions.jsonl`。原始 profiler 摘要及哈希见 `../evidence/optimization-history.json`。

## 新仓迁移

新仓已有 Op、CallSpec、注册、5 个 workload 和 benchmark。仅新增独立 Cumsum 优化内核，并修改 scans.py 的 Cumsum 工厂调用和通用输出裁剪；其余算子保持原样。

本次按新仓 workload 重新测量原有 NPU 基线和优化版。两次 FFTS 采集在测算子前因驱动 profiling 通道 ret=35 失败；改用显式标注的 NPU Event 计时，3 次 warmup、15 次测量、每次清 1 GiB 缓存，报告全量中位数。数据见 `../perf/summary.csv`，不与历史 FFTS 均值混算。

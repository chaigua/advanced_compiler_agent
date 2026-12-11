# Profiling 证据

本次新仓测量：FFTS 采集通道启动失败，驱动错误为 HDC session ret=35，未产生 kernel 时间戳。两次失败尝试保留在 `/home/db/cumsum-newrepo-20261210/run-01/`、`run-02/`；见 profiler-attempts.json。正式性能表使用单独标注的 NPU Event 结果，没有将缺失计数器写成有效采集。

历史 2026-12-07 采集来自相同优化计算实现：56 个 Vector blocks，Cube 占比 0，Vector 流水占比 88.2%，MTE2 71.9%，MTE3 70.5%。流水可重叠，三个百分比不能相加，也不是 MFU。

主要瓶颈：softplus、重排及带 carry 的扫描形成 Vector 指令压力，搬运与计算的重叠已经较充分。部分历史 CANN 访存计数不可靠，本次也未得到有效物理 HBM 流量，MBU 使用张量字节数估算。

历史数据位置和文件哈希见 optimization-history.json。当前代码仅复用已验证优化并做接口适配，本次没有重新开展候选搜索。

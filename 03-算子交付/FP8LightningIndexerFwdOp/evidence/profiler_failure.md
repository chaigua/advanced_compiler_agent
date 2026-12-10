# 本次 FFTS 采集阻塞

2026-12-10，0 卡健康状态 OK，30 项 NPU 回归已通过。公开 Op 的首次 profiler 采样以及独立加法探针均未生成 FFTS 设备记录。

本任务 plog 报告 `drvHdcSessionConnect ret=35`、`Failed to GetAllChannels`。本机 `ascend_hal_error.h` 将 35 定义为 `DRV_ERROR_REMOTE_NOT_LISTEN`；[华为 HDC 接口说明](https://www.hiascend.com/doc_center/source/zh/canncommercial/800/openform/instguide310/CANN%E5%95%86%E7%94%A8%E7%89%88%208.0.0%20%E8%BD%AF%E4%BB%B6%E5%AE%89%E8%A3%85%E6%8C%87%E5%8D%97%20%20%28%E5%BC%80%E6%94%BE%E6%80%81%2C%20Atlas%20%E6%8E%A8%E7%90%86%E7%B3%BB%E5%88%97%29%2001.pdf#page=56)同样将它解释为服务端未监听。

原始路径见 `profiler_failure.json`。未修改公共计时器、重启设备服务、重置 NPU 或终止其他用户进程；失败采样不参与性能计算。

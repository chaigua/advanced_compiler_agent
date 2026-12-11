# SSDChunkStateFwdOp 性能汇总

每轮 15 次样本取中位数，再取三轮中位数；原始样本完整保留在 runs/。时间单位为 μs。MBU 为模型估算的有效 MBU。

| 用例 | baseline μs | 优化 μs | 加速比 | baseline MFU | 优化 MFU | baseline MBU | 优化 MBU |
|---|---:|---:|---:|---:|---:|---:|---:|
| mamba2-780m-float16-float32 | 551.921 | 36.040 | 15.31× | 1.55% | 23.71% | 6.00% | 91.83% |
| mamba2-780m-bfloat16-float32 | 552.052 | 34.653 | 15.93× | 1.55% | 24.66% | 6.00% | 95.51% |
| mamba2-2p7b-bfloat16-float32 | 1798.803 | 75.564 | 23.81× | 1.58% | 37.70% | 6.08% | 144.84% |
| mamba2-780m-seq-idx-float16-float32 | 689.105 | 34.074 | 20.22× | 1.24% | 25.08% | 4.80% | 97.16% |
| mamba2-780m-seq-idx-bfloat16-float32 | 682.602 | 33.991 | 20.08× | 1.25% | 25.14% | 4.85% | 97.40% |
| mamba2-1p3b-float16-float32 | 15265.191 | 701.233 | 21.77× | 1.19% | 26.00% | 4.60% | 100.21% |

| 用例 | 实现 | 三轮中位数 μs | 全部样本最小–最大 μs |
|---|---|---|---:|
| mamba2-780m-float16-float32 | baseline | 558.532, 551.921, 551.176 | 548.239–576.754 |
| mamba2-780m-float16-float32 | optimized | 37.891, 36.040, 34.326 | 32.654–55.305 |
| mamba2-780m-bfloat16-float32 | baseline | 552.052, 552.058, 550.538 | 543.896–559.288 |
| mamba2-780m-bfloat16-float32 | optimized | 35.314, 34.653, 33.781 | 29.193–618.092 |
| mamba2-2p7b-bfloat16-float32 | baseline | 1797.479, 1802.136, 1798.803 | 1790.813–1806.298 |
| mamba2-2p7b-bfloat16-float32 | optimized | 75.935, 75.564, 74.708 | 73.416–81.986 |
| mamba2-780m-seq-idx-float16-float32 | baseline | 688.601, 689.105, 690.252 | 682.259–698.975 |
| mamba2-780m-seq-idx-float16-float32 | optimized | 34.074, 34.683, 33.896 | 32.582–37.434 |
| mamba2-780m-seq-idx-bfloat16-float32 | baseline | 680.485, 682.602, 686.407 | 677.254–707.625 |
| mamba2-780m-seq-idx-bfloat16-float32 | optimized | 47.697, 30.330, 33.991 | 26.801–54.998 |
| mamba2-1p3b-float16-float32 | baseline | 15274.188, 15261.600, 15265.191 | 15231.813–15313.227 |
| mamba2-1p3b-float16-float32 | optimized | 701.233, 700.548, 704.257 | 696.750–820.849 |

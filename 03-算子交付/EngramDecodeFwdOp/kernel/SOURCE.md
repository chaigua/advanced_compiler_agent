# Kernel 来源

- 算子：`EngramDecodeFwdOp`
- 生效实现（生产报告实际导入）：`tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/sequence_modeling/engram_decode`

## 快照文件

| 文件 | 来源 | sha256 |
|---|---|---|
| `kernel/sequence_modeling/engram_decode/engram_decode.py` | `TileOPs/tileops/kernels/sequence_modeling/engram_decode/engram_decode.py` | `8d0590ab6daceb23ed24888ef22a142da9022e3c3de71f83e24687a5683de796` |
| `kernel/sequence_modeling/engram_decode/engram_decode_kernel/__init__.py` | `TileOPs/tileops/kernels/sequence_modeling/engram_decode/engram_decode_kernel/__init__.py` | `7dc7ca536c4b36c02eaed707707cf9c58efbccfd0c951779025b51f4a80271f7` |
| `kernel/sequence_modeling/engram_decode/engram_decode_kernel/perf_opt/__init__.py` | `TileOPs/tileops/kernels/sequence_modeling/engram_decode/engram_decode_kernel/perf_opt/__init__.py` | `19c12823c3b52a7b7183e14828958f8ac9609c311313b8b6484c4e211cf2c215` |
| `kernel/sequence_modeling/engram_decode/engram_decode_kernel/perf_opt/EngramDecodeFwdOp.py` | `TileOPs/tileops/kernels/sequence_modeling/engram_decode/engram_decode_kernel/perf_opt/EngramDecodeFwdOp.py` | `6c647f7d111ee97b3e6c09e8f14b28b17713ee982923a40977093a5faeb73957` |

## TileOPs-ascend950 落点

> 本 PR 只交付 `examples/TileOPs` 的生效件快照与验收数据；`TileOPs-ascend950` 中的落点如果是旧实现/独立实现，**未在本 PR 中替换为 perf_opt 版**。

- 状态：**已注册**
- 落点：`TileOPs-ascend950/src/tileops/kernels/ascend/sequence_modeling/decode.py`（sha256 `aa16c45380bf18c9…`）
- 说明：已注册：register_kernel_type("EngramDecodeFwdOp", "ascend", ...)。

- 生产报告：`20261125_005026_893589_EngramDecodeFwdOp`
# 交付仓 kernel 移植套件（ascend 落点）

> 样板：MoEPostPermuteFwdOp（2026-12-10 验证通过：import/注册 OK、单次正确、连续 10 次稳定、输入不变）
> 目标仓（本站点副本）：`~/advanced-compiler/team/lixing/work/tileops-ascend950-site`

## 一、交付仓的三层结构

```
src/tileops/_ops/<family>/<op>.py             # Op 类（调用方，通常已存在）
src/tileops/kernels/<family>/call_spec.py     # <Op>Call + <Op>FwdInterface（通常已存在）
src/tileops/kernels/ascend/<family>/<k>.py    # ← 要新写的 Kernel
src/tileops/kernels/ascend/<family>/__init__.py
```

## 二、五步移植法

### 1. 交付件入仓
把任务目录的 `perf_opt/<Op>.py` 原样复制为
`src/tileops/kernels/ascend/<family>/<op>_kernel.py`（保留原函数，不改其内部）。

### 2. 写适配层
`src/tileops/kernels/ascend/<family>/<op>.py`：

```python
from typing import ClassVar, Optional
import torch
from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.<family>.call_spec import <Op>Call, <Op>FwdInterface
from tileops.kernels.ascend.<family>.<op>_kernel import <fn>

class Ascend<Op>Kernel(Kernel, <Op>FwdInterface):
    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call):        # 形状/类型/dtype 的准入条件，按 call_spec 的字段写
        ...
        return super().refusal(call)

    def __init__(self, call):
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.input_dtype

    def forward(self, *args, **kwargs):   # 签名必须与 <Op>FwdInterface.forward 完全一致
        self._require_devices(...)
        # 参数顺序以接口为准，不要以交付件的函数签名为准（MoEPost 两者顺序相反）
        return <fn>(... 按交付件签名的顺序传 ...)

register_kernel_type("<Op>", "ascend", Ascend<Op>Kernel)
```

**两个高频坑**：
- **接口与交付件的参数顺序可能不同**（MoEPost：接口是 `expert_output, inverse_indices, topk_weights`，交付件是 `expert_output, topk_weights, inverse_indices`）；
- **输出缓冲**：交付件若 `out=None` 自行分配，包装层按需传 `torch.zeros`（MoEPost 曾出现后续调用读到上一次结果的迹象；零初始化可兜底，但优先查根因）。

### 3. 包导出
`src/tileops/kernels/ascend/<family>/__init__.py` 加 import 与 `__all__`。

### 4. 四项验收（缺一不可）

| # | 项 | 命令/方法 |
|---|---|---|
| 1 | import + 注册 | `python -c "from tileops.kernels.ascend.<f>.<op> import Ascend<Op>Kernel"` |
| 2 | 单次调用正确 | 构造 `<Op>Call(...)`，与 CPU golden 比对，`rel ≤ 1e-2`（bf16） |
| 3 | **连续 10 次稳定** | 同进程循环 10 次，每次 `rel` 都达标 |
| 4 | **输入不变** | 每次调用后 `torch.equal(input, input0)` 全 True |

### 5. 记录
在 `06-交付说明/` 追加一行：`<Op>：落点 <path>，四项验收 4/4 通过（日期）`。

## 三、剩余 6 个的接口与顺序

| 顺序 | 算子 | 交付仓接口 | 备注 |
|---|---|---|---|
| 1 | IndexedExpertMLP | `IndexedExpertGateUpFwdInterface` + `IndexedExpertDownFwdInterface` + `IndexedRouteStatsFwdInterface` | 三段，工作量 ≈ 3×MoEPost |
| 2 | GLA | `linear_attention` 单接口 | 张量多，注意 `scale`/`has_initial_state` 字段 |
| 3 | DeltaNet | `DeltaNetFwdInterface.forward(q,k,v,beta)` | 有 recurrent 状态与 `cu_seqlens` |
| 4 | GQA | `attention` 单接口 | 参数最多（窗口/softcap/rope） |
| 5 | MLA | `attention` 单接口 | `seq_lens` 分桶 |
| 6 | FusedMoE | 复合（routing + pre/post permute + experts） | 需要串多个既有接口，最后做 |

## 四、已验证的坏味道（先查再写）

1. 接口参数顺序 ≠ 交付件函数顺序 → 一定按接口写；
2. 交付件首次/后续调用不一致 → 先查是否卡上并发（停掉其它任务后再测），再查 kernel 状态；
3. 输入被 kernel 改写 → 违反接口"all inputs are read concurrently"，必须修 kernel 或克隆输入；
4. `USE_AGG`/分段聚合类路径 → 用恒等索引和随机索引两种输入各测一次。

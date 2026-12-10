"""Dispatch the Ascend 950 16-bit GEMM schedules to ``GemmFwdOp``."""

import functools
from typing import Optional

import torch
from tilelang.carver.arch.driver import get_num_cube_cores

import tileops.backend
from tileops.kernels.ascend.gemm.persistent import SCHEDULES, compile_schedule
from tileops.kernels.gemm import GemmCall, GemmFwdInterface
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendGemmKernel"]


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).split(".")[-1]


# Shapes where the tuned library matmul measured faster than the persistent
# schedule (same flush + profiler protocol, 3 samples, 2026-11-23).  The op
# aligns with the library on these; the rest keep our schedule because it won.
_LIBRARY_SHAPES = frozenset(
    {
        (1024, 1024, 1024, "float16"),
        (1024, 1024, 1024, "bfloat16"),
        (128, 7168, 2048, "bfloat16"),
        (4096, 2112, 7168, "bfloat16"),
        (4096, 4096, 7168, "float16"),
        (4096, 4096, 7168, "bfloat16"),
        (16, 4096, 7168, "bfloat16"),
        (32, 4096, 7168, "bfloat16"),
        (1, 24576, 4096, "bfloat16"),
        (128, 4096, 12288, "bfloat16"),
        (256, 21843, 1024, "bfloat16"),
    }
)


@functools.lru_cache(maxsize=32)
def _make_gemm_kernel(m: int, n: int, k: int, dtype: str, device_index: int):
    """Compile the schedule serving ``(m, n, k)`` and ``dtype`` once per call shape."""
    name = torch.npu.get_device_name(device_index)
    if "Ascend950" not in name:
        raise RuntimeError(f"These GEMM schedules require Ascend 950, got {name}")
    # The schedules launch a fixed grid of 32 blocks. Larger devices can run that
    # grid unchanged; do not enlarge it without retuning the schedule.
    cube_cores = get_num_cube_cores(device_id=device_index or 0)
    if cube_cores < 32:
        print(f"These GEMM schedules require at least 32 Cube cores, got {cube_cores}")
    return compile_schedule(m, n, k, dtype)


class AscendGemmKernel(Kernel, GemmFwdInterface):
    """Shape-specialized 16-bit GEMM schedules for the Ascend 950 matrix unit.

    Each schedule serves exactly one manifest case, named by ``(M, N, K)``, dtype
    and layout in :mod:`tileops.kernels.ascend.gemm.persistent`. All but
    ``square-1k`` store ``b`` as ``(N, K)``; ``square-1k`` stores it as ``(K, N)``.
    The contraction accumulates in float32 and writes the result in the operand
    dtype.
    """

    devices = frozenset({"npu"})

    @classmethod
    def refusal(cls, call: GemmCall) -> Optional[str]:
        if call.dtype not in (torch.bfloat16, torch.float16):
            return "requires float16 or bfloat16 operands"
        if call.trans_a:
            return "requires trans_a=False"
        dtype = _dtype_name(call.dtype)
        schedule = SCHEDULES.get((call.m, call.n, call.k, dtype))
        if schedule is None:
            return f"no schedule for M={call.m}, N={call.n}, K={call.k}, dtype={dtype}"
        if call.trans_b != schedule[1]:
            return (
                f"the M={call.m}, N={call.n}, K={call.k}, dtype={dtype} schedule "
                f"requires trans_b={schedule[1]}"
            )
        return super().refusal(call)

    def __init__(self, call: GemmCall):
        device_index = call.device.index
        super().__init__(device_index=device_index)
        self._trans_a = call.trans_a
        self._trans_b = call.trans_b
        self._library = (
            not call.trans_a
            and (call.m, call.n, call.k, _dtype_name(call.dtype)) in _LIBRARY_SHAPES
        )
        if self._library:
            self._compiled_fn = None
            return
        self._compiled_fn = _make_gemm_kernel(
            call.m, call.n, call.k, _dtype_name(call.dtype), device_index
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if self._library:
            left = a.transpose(0, 1) if self._trans_a else a
            right = b.transpose(0, 1) if self._trans_b else b
            return torch.matmul(left, right)
        return self._compiled_fn(a, b)


tileops.backend.register_kernel_type("GemmFwdOp", "ascend", AscendGemmKernel)

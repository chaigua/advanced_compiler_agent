"""Ascend 950 dense attention backward: C75 and the padded general implementation."""

from typing import ClassVar

import torch
import torch.nn.functional as F

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.attention import gqa_dense_bwd_impl as impl
from tileops.kernels.attention.call_spec import AttentionCall, GQADenseBwdInterface
from tileops.kernels.kernel_base import Kernel


class AscendGQADenseBwdKernel(Kernel, GQADenseBwdInterface):
    """Separate dQ and dK/dV passes, with padding for irregular shapes and masked scores."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    general = True
    fused = False
    cached_delta = False
    builder_name = "_backward"

    @classmethod
    def refusal(cls, call: AttentionCall) -> str | None:
        if call.dtype not in (torch.float16, torch.bfloat16):
            return "requires float16 or bfloat16"
        if min(call.batch, call.max_seqlen_q, call.dim, call.heads_kv) <= 0:
            return "requires positive shapes"
        if call.max_seqlen_q != call.seqlen_kv or call.heads % call.heads_kv:
            return "requires square attention and H divisible by H_kv"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: AttentionCall):
        return call, lambda: cls(call)

    def __init__(self, call: AttentionCall) -> None:
        super().__init__(device_index=call.device.index)
        self.dtype = call.dtype
        scale = call.dim**-0.5 if call.sm_scale is None else call.sm_scale
        args = (
            call.batch,
            call.max_seqlen_q,
            call.heads,
            call.heads_kv,
            call.dim,
            self.dtype_str,
            call.is_causal,
            call.window_size_left,
            call.window_size_right,
            scale,
            call.softcap,
        )
        if self.fused:
            if self.cached_delta:
                self.stats = impl._scaled_delta(
                    call.batch, call.max_seqlen_q, call.heads, call.dim, scale, self.dtype_str
                )
            self.kv_grad = getattr(impl, self.builder_name)(*args, True, True)
        else:
            self.stats = impl._row_stats(
                call.batch, call.max_seqlen_q, call.heads, call.dim, scale, self.dtype_str
            )
            self.q_grad = impl._backward(*args, False)
            self.kv_grad = impl._backward(*args, True)

    def forward(self, do, q, k, v, o, lse):
        self._require_devices(do=do, q=q, k=k, v=v, o=o, lse=lse)
        do, lse = do.contiguous(), lse.contiguous()
        if self.fused:
            if self.cached_delta:
                stats, dq_zero = self.stats(o.contiguous(), do)
                dq = dq_zero.view_as(q)
            else:
                stats, dq = o.contiguous(), torch.zeros_like(q)
            dk, dv = self.kv_grad(
                q.contiguous(), k.contiguous(), v.contiguous(), do, lse, stats, dq
            )
            return dq.to(q.dtype), dk, dv

        delta, log2 = self.stats(
            o.contiguous().view(-1, o.shape[-1]), do.view(-1, do.shape[-1]), lse
        )
        length, dim = q.shape[1], q.shape[-1]

        def aligned(x):
            if length % 64 or dim % 16:
                return F.pad(x, (0, (-dim) % 16, 0, 0, 0, (-length) % 64)).contiguous()
            return x.contiguous()

        if length % 64:
            log2 = F.pad(log2, (0, (-length) % 64), value=float("inf"))
            delta = F.pad(delta, (0, (-length) % 64))
        args = (*(aligned(x) for x in (q, k, v, do)), log2, delta)
        dq = self.q_grad(*args)
        dk, dv = self.kv_grad(*args)
        return tuple(x[:, :length, :, :dim].contiguous() for x in (dq, dk, dv))


class _FusedDenseBwdKernel(AscendGQADenseBwdKernel):
    general = False
    fused = True

    @classmethod
    def refusal(cls, call):
        if call.dim != 128 or call.max_seqlen_q % 128:
            return "requires D=128 and S divisible by 128"
        if call.softcap > 0 or call.uses_sliding_window:
            return "requires no softcap and no sliding window"
        return super().refusal(call)


class AscendGQAStagedBwdKernel(_FusedDenseBwdKernel):
    """Shared K/V tiles for grouped query heads; dQ accumulates in the same pass."""

    builder_name = "_backward_staged"

    @classmethod
    def refusal(cls, call):
        if call.heads <= call.heads_kv:
            return "requires grouped query heads"
        return super().refusal(call)


class AscendMHARegularBwdKernel(_FusedDenseBwdKernel):
    """MHA with one head per tile program."""

    builder_name = "_backward_regular"

    @classmethod
    def refusal(cls, call):
        if call.heads != call.heads_kv:
            return "requires MHA"
        return super().refusal(call)


class AscendMHAGroupedBwdKernel(AscendMHARegularBwdKernel):
    """Pack four MHA heads into one scheduling group."""

    builder_name = "_backward_mha_group128"
    preferred_over: ClassVar[frozenset[str]] = frozenset({"ascend_mha_regular"})

    @classmethod
    def refusal(cls, call):
        if call.heads % 4:
            return "requires a head count divisible by four"
        return super().refusal(call)


class AscendMHAGlobalDeltaBwdKernel(AscendMHAGroupedBwdKernel):
    """Long MHA: calculate scaled delta once before the grouped backward pass."""

    builder_name = "_backward_mha_global_delta"
    cached_delta = True
    preferred_over: ClassVar[frozenset[str]] = frozenset({"ascend_mha_grouped"})

    @classmethod
    def refusal(cls, call):
        if call.max_seqlen_q < 2048:
            return "requires S >= 2048"
        return super().refusal(call)


for key, kernel in (
    ("ascend_general", AscendGQADenseBwdKernel),
    ("ascend_gqa_staged", AscendGQAStagedBwdKernel),
    ("ascend_mha_regular", AscendMHARegularBwdKernel),
    ("ascend_mha_grouped", AscendMHAGroupedBwdKernel),
    ("ascend_mha_global_delta", AscendMHAGlobalDeltaBwdKernel),
):
    register_kernel_type("GQADenseBwdOp", key, kernel)

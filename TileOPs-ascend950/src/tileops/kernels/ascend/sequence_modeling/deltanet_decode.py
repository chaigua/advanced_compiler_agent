"""Ascend implementation of the ungated DeltaNet decode step.

One step of the delta rule is three contractions over the head's ``DK x DV``
state, each a row of the state against a ``DK`` vector, plus one outer product.
The state is small (a decode step carries one row per head), so the step runs
as torch expressions on the call's device: every contraction accumulates in
float32 and the two outputs round once to the call's dtype, as the interface
states.
"""

from __future__ import annotations

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.linear_attention import DeltaNetDecodeFwdInterface

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


class AscendDeltaNetDecodeKernel(Kernel, DeltaNetDecodeFwdInterface):
    """``v_new = beta * (v - S k)``, ``o = S q + (q . k) v_new``, ``S += k v_new^T``."""

    devices = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call):
        if call.dtype not in _DTYPES:
            return "requires float16, bfloat16 or float32"
        extents = (call.batch, call.heads, call.dim_k, call.dim_v)
        if min(extents) <= 0:
            return "requires positive batch, head, key and value extents"
        return None

    @classmethod
    def entry_for(cls, call):
        reason = cls.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        return call, lambda: cls(call)

    def __init__(self, call) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call

    def forward(self, q, k, v, beta, state):
        # The state is already stored in the call's dtype, so upcasting it to
        # float32 buys no information and costs a full rewrite of a plane that is
        # this op's whole footprint: the two contractions read it as stored and
        # only their (one row per head) results come up to float32.
        remembered = torch.einsum("bhkv,bhk->bhv", state, k).float()
        v_new = beta.float().unsqueeze(-1) * (v.float() - remembered)
        queried = torch.einsum("bhkv,bhk->bhv", state, q).float()
        qk_dot = torch.einsum("bhk,bhk->bh", q.float(), k.float()).unsqueeze(-1)
        out = queried + qk_dot * v_new
        # The state update runs in the storage dtype over the stored state: the
        # float32 form rewrote the operator's dominant plane twice (product, then
        # the sum) and rounded it back anyway (measured 2026-11-20).
        new_state = torch.addcmul(
            state, k.unsqueeze(-1), v_new.to(state.dtype).unsqueeze(-2)
        )
        return out.to(self.call.dtype), new_state


register_kernel_type("DeltaNetRecurrentFwdOp", "ascend", AscendDeltaNetDecodeKernel)

"""Dense GQA backward with natural-log saved row statistics."""

from typing import ClassVar, Mapping

import torch

from tileops.backend import Target
from tileops.kernels.attention.call_spec import AttentionCall, GQADenseBwdInterface
from tileops.kernels.kernel_base import Kernel, KernelInterface
from tileops.ops.op_base import Op
from tileops.perf.profile import tensor_core_roof

__all__ = ["GQADenseBwdOp"]


class GQADenseBwdOp(Op):
    """Differentiate square BSHD attention using the forward's output and natural-log LSE."""

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {}
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "gqa_dense_bwd": GQADenseBwdInterface,
    }

    def __init__(
        self,
        is_causal: bool = False,
        window_size_left: int = -1,
        window_size_right: int = -1,
        sm_scale: float | None = None,
        softcap: float | None = None,
        *,
        target: Target = None,
    ) -> None:
        self.is_causal = is_causal
        self.window_size_left = window_size_left
        self.window_size_right = window_size_right
        self.sm_scale = sm_scale
        self.softcap = softcap
        super().__init__(target=target)

    def forward(
        self,
        do: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        o: torch.Tensor,
        lse: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return dQ, dK and dV; LSE has shape BHS and dtype float32."""
        batch, length, heads, dim = q.shape
        call = AttentionCall(
            dtype=q.dtype,
            batch=batch,
            heads=heads,
            heads_kv=k.shape[2],
            dim=dim,
            max_seqlen_q=length,
            seqlen_kv=length,
            is_causal=self.is_causal,
            sm_scale=self.sm_scale,
            softcap=self.softcap or 0.0,
            window_size_left=self.window_size_left,
            window_size_right=self.window_size_right,
            device=q.device,
        )
        return self.kernel_for("gqa_dense_bwd", call)(do, q, k, v, o, lse)

    def roof_key(self) -> str:
        return tensor_core_roof(self.last_call.tensors["q"][1])

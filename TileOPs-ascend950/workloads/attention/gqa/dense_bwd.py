"""Inputs and FP32 mathematical reference for natural-log dense GQA backward."""

import torch

from workloads.attention.gqa.call_metadata import _dtype
from workloads.attention.gqa.dense import dense_gqa_logits, dense_gqa_ref
from workloads.device import run_device
from workloads.numerics import Exact, reference_tolerance, zeroed_input
from workloads.workload_base import CallWorkload, WorkloadBase

__all__ = ["GQADenseBwdCall", "GQADenseBwdWorkload"]


class GQADenseBwdWorkload(WorkloadBase):
    def __init__(
        self,
        batch,
        heads,
        heads_kv,
        seq_len,
        dim,
        is_causal,
        dtype,
        window_size_left=-1,
        window_size_right=-1,
        sm_scale=None,
        softcap=None,
    ):
        self.batch, self.heads, self.heads_kv = batch, heads, heads_kv
        self.seq_len, self.dim, self.dtype = seq_len, dim, dtype
        self.is_causal = is_causal
        self.window_size_left, self.window_size_right = window_size_left, window_size_right
        self.sm_scale, self.softcap = sm_scale, softcap

    def _options(self):
        return dict(
            heads=self.heads,
            heads_kv=self.heads_kv,
            is_causal=self.is_causal,
            sm_scale=self.sm_scale,
            softcap=self.softcap,
            window_size_left=self.window_size_left,
            window_size_right=self.window_size_right,
        )

    def gen_inputs(self):
        def rand(heads):
            return torch.randn(
                self.batch, self.seq_len, heads, self.dim, dtype=self.dtype, device=run_device()
            )

        q, k, v, do = rand(self.heads), rand(self.heads_kv), rand(self.heads_kv), rand(self.heads)
        with torch.no_grad():
            o = dense_gqa_ref(q, k, v, **self._options()).contiguous()
            lse = torch.logsumexp(dense_gqa_logits(q, k, **self._options()), dim=-1)
        return do, q, k, v, o, lse

    def ref_program(self, do, q, k, v, o, lse):
        """Differentiate FP32 dense attention and round each gradient once to storage dtype."""
        do = do.masked_fill(torch.isneginf(lse).transpose(1, 2)[..., None], 0)
        with torch.enable_grad():
            qf, kf, vf = (x.detach().float().requires_grad_(True) for x in (q, k, v))
            out = dense_gqa_ref(qf, kf, vf, **self._options())
            gradients = torch.autograd.grad(out, (qf, kf, vf), do.float())
        return tuple(g.to(q.dtype) for g in gradients)

    def verification(self, *inputs):
        tolerance = reference_tolerance(self.dtype)
        # Tile-rounded scores and accumulators need an absolute floor near zero.
        # The padded, capped/windowed path also rounds intermediate dS to storage dtype.
        general = (
            self.dim != 128
            or self.seq_len % 128
            or self.softcap
            or (self.window_size_left >= 0 or self.window_size_right >= 0)
        )
        return Exact(
            controls=(zeroed_input(0, "output-gradient-zeroed"),),
            atol=max(0.012 if general else 0.005, tolerance["atol"]),
            rtol=0.03 if general else tolerance["rtol"],
        )


class GQADenseBwdCall(CallWorkload, GQADenseBwdWorkload):
    """A manifest call whose saved output and natural-log LSE come from its forward."""

    def __init__(self, call):
        CallWorkload.__init__(self, call)
        i = call.indices
        GQADenseBwdWorkload.__init__(
            self,
            i["B"],
            i["H"],
            i["H_kv"],
            i["S"],
            i["D"],
            call.params["is_causal"],
            _dtype(call, "q"),
            call.params["window_size_left"],
            call.params["window_size_right"],
            call.params["sm_scale"],
            call.params["softcap"],
        )

    gen_inputs = GQADenseBwdWorkload.gen_inputs

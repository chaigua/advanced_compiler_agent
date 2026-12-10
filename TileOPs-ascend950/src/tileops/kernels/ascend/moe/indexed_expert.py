"""Ascend implementation of the indexed small-route expert MLP.

The indexed op serves the decode shapes, where the routes are few enough that
each routed row is a GEMM of its own and no permuted expert layout is worth
building.  Its four stages follow
:mod:`tileops.kernels.moe.indexed_expert_gemm` one for one: the per-expert
route statistics, the gate/up projection with its gated activation, the down
projection, and the weighted reduction.

Each stage runs as torch expressions on the call's device.  The shapes are
small by construction (``T * K <= 2 * E`` is what selects this op), so a tiled
kernel launch would cost more than the arithmetic it replaced; every stage
still accumulates in float32 and casts once on the store, as the interfaces
state.
"""

from __future__ import annotations

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.moe import (
    IndexedExpertDownFwdInterface,
    IndexedExpertGateUpFwdInterface,
    IndexedRouteStatsFwdInterface,
    IndexedWeightedReduceFwdInterface,
)

_DTYPES = (torch.float16, torch.bfloat16)


class _IndexedAscendKernel(Kernel):
    """The call checks and device plumbing the four stages share."""

    devices = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call):
        if call.dtype not in _DTYPES:
            return "requires float16 or bfloat16 activations"
        extents = (
            call.num_tokens,
            call.top_k,
            call.num_experts,
            call.hidden_size,
            call.ffn_size,
        )
        if min(extents) <= 0:
            return "requires positive token, route, expert, hidden and ffn extents"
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

    def _routes(self, expert_ids):
        """Flatten ``(T, K)`` route ids, and say which token each route came from."""
        c = self.call
        ids = expert_ids.reshape(-1).to(torch.int64)
        tokens = torch.arange(c.num_tokens, device=ids.device).repeat_interleave(c.top_k)
        return ids, tokens


class AscendIndexedRouteStatsKernel(_IndexedAscendKernel, IndexedRouteStatsFwdInterface):
    """Count each expert's routes, rank each route, and list the routes per expert."""

    def forward(self, expert_ids, out):
        c = self.call
        ids, _ = self._routes(expert_ids)
        routes = ids.numel()
        counts = torch.bincount(ids, minlength=c.num_experts).to(torch.int32)
        # A stable sort keeps routes in (token, slot) order inside each expert.
        sorted_ids, order = torch.sort(ids, stable=True)
        starts = counts.to(torch.int64).cumsum(0) - counts
        ranks_sorted = (
            torch.arange(routes, device=ids.device, dtype=torch.int64) - starts[sorted_ids]
        )
        ranks = torch.empty(routes, dtype=torch.int32, device=ids.device)
        ranks[order] = ranks_sorted.to(torch.int32)
        lists = torch.zeros(c.num_experts * c.num_tokens, dtype=torch.int32, device=ids.device)
        lists.scatter_(0, sorted_ids * c.num_tokens + ranks_sorted, order.to(torch.int32))
        out[: c.num_experts] = counts
        out[c.num_experts : c.num_experts + routes] = ranks
        out[c.num_experts + routes :] = lists
        return out


class AscendIndexedExpertGateUpKernel(_IndexedAscendKernel, IndexedExpertGateUpFwdInterface):
    """Project each route onto its expert's gate and up rows, then ``silu(gate) * up``."""

    def forward(self, a, weights, expert_ids, route_metadata=None, out=None):
        c = self.call
        ids, _ = self._routes(expert_ids)
        routes = c.num_tokens * c.top_k
        hidden = a.reshape(c.num_tokens, c.hidden_size)
        result = torch.empty(routes, c.ffn_size, dtype=torch.float32, device=a.device)
        # Pad each *selected* expert's routes to the widest one and run one batched
        # matmul in the storage dtype.  Reading the whole expert table dominated the
        # decode shapes (805 MiB of weights for 8 routes, and casting them to
        # float32 tripled that), so only the experts the routing selected are read.
        # The single host read of ``counts`` names both the widest expert and which
        # experts those are; it replaces the ``int(counts.max())`` sync.
        counts = torch.bincount(ids, minlength=c.num_experts)
        counts_list = counts.tolist()
        width = max(counts_list)
        active = torch.tensor(
            [e for e, n in enumerate(counts_list) if n], dtype=torch.int64, device=ids.device
        )
        starts = counts.cumsum(0) - counts
        # Rank each route inside its expert from the stable sort (float32 ids:
        # the int64 sort falls back to the AI CPU).  ``flat`` maps (expert, rank)
        # to the route that fills that slot; padding slots keep route 0.
        order = torch.argsort(ids.float(), stable=True)
        expert_sorted = ids[order]
        ranks = torch.arange(routes, device=ids.device) - starts[expert_sorted]
        flat = torch.zeros(c.num_experts * width, dtype=torch.int64, device=ids.device)
        flat[expert_sorted * width + ranks] = order
        route_idx = flat.view(c.num_experts, width)[active]
        valid = torch.arange(width, device=ids.device).view(1, -1) < counts[active].view(-1, 1)
        token_idx = torch.div(route_idx, c.top_k, rounding_mode="floor")
        rows = hidden[token_idx]
        projected = torch.bmm(rows, weights.index_select(0, active).transpose(1, 2)).float()
        gate, up = projected[..., : c.ffn_size], projected[..., c.ffn_size :]
        result[route_idx[valid]] = (torch.nn.functional.silu(gate) * up)[valid]
        result = result.view(c.num_tokens, c.top_k, c.ffn_size).to(c.dtype)
        if out is not None:
            out.copy_(result)
            return out
        return result


class AscendIndexedExpertDownKernel(_IndexedAscendKernel, IndexedExpertDownFwdInterface):
    """Contract each route's activated row with its expert's down projection."""

    def forward(self, a, weights, expert_ids, route_metadata=None, out=None):
        c = self.call
        ids, _ = self._routes(expert_ids)
        routes = c.num_tokens * c.top_k
        activated = a.reshape(routes, c.ffn_size)
        result = torch.empty(routes, c.hidden_size, dtype=torch.float32, device=a.device)
        # Same padded batched form over the selected experts as the gate/up stage.
        counts = torch.bincount(ids, minlength=c.num_experts)
        counts_list = counts.tolist()
        width = max(counts_list)
        active = torch.tensor(
            [e for e, n in enumerate(counts_list) if n], dtype=torch.int64, device=ids.device
        )
        starts = counts.cumsum(0) - counts
        order = torch.argsort(ids.float(), stable=True)
        expert_sorted = ids[order]
        ranks = torch.arange(routes, device=ids.device) - starts[expert_sorted]
        flat = torch.zeros(c.num_experts * width, dtype=torch.int64, device=ids.device)
        flat[expert_sorted * width + ranks] = order
        route_idx = flat.view(c.num_experts, width)[active]
        valid = torch.arange(width, device=ids.device).view(1, -1) < counts[active].view(-1, 1)
        rows = activated[route_idx]
        projected = torch.bmm(rows, weights.index_select(0, active).transpose(1, 2)).float()
        result[route_idx[valid]] = projected[valid]
        result = result.view(c.num_tokens, c.top_k, c.hidden_size).to(c.dtype)
        if out is not None:
            out.copy_(result)
            return out
        return result


class AscendIndexedWeightedReduceKernel(
    _IndexedAscendKernel, IndexedWeightedReduceFwdInterface
):
    """Weight each route, sum the route axis in float32, and apply the scaling factor."""

    def forward(self, expert_output, topk_weights, output):
        c = self.call
        weighted = expert_output.float() * topk_weights.float().unsqueeze(-1)
        result = weighted.sum(dim=1) * c.routed_scaling_factor
        output.copy_(result.to(c.dtype))
        return output


register_kernel_type("IndexedExpertMLPFwdOp", "ascend_route_stats", AscendIndexedRouteStatsKernel)
register_kernel_type(
    "IndexedExpertMLPFwdOp", "ascend_expert_gate_up", AscendIndexedExpertGateUpKernel
)
register_kernel_type("IndexedExpertMLPFwdOp", "ascend_expert_down", AscendIndexedExpertDownKernel)
register_kernel_type(
    "IndexedExpertMLPFwdOp", "ascend_weighted_reduce", AscendIndexedWeightedReduceKernel
)

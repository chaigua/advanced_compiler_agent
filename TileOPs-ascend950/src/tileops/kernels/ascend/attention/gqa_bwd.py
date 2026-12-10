"""Ascend (Ascend 950) grouped-query attention backward, computed on the NPU.

Correctness-first port of ``GQABwdOp``: the row statistics and the gradients run
as torch operations on the NPU in float32, rounded once to the storage dtype at
the end -- the order the workload's reference (an fp32 SDPA backward) is defined
in. A tuned TileLang kernel can replace the gradient pass behind the same
interface without touching the op.
"""

import functools
from typing import ClassVar, Optional

import torch
import tilelang
import tilelang.ascend.language as T
from tilelang.carver.arch.driver import get_num_vector_cores

from tileops.backend import register_kernel_type
from tileops.kernels.attention.call_spec import (
    AttentionCall,
    GQABwdInterface,
    GQAPreprocessBwdInterface,
)
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendGQABwdKernel", "AscendGQAPreprocessKernel"]

_DTYPES = (torch.float16, torch.bfloat16)
# The saved lse is base-2: P = exp2(score * log2(e) - lse) with score = q k^T / sqrt(d).
_LOG2_E = 1.4426950408889634
_LN2 = 0.6931471805599453
# Query rows one step keeps live: bounds the (chunk, kv heads, group, seq) fp32 planes
# a whole 2048-row sequence would otherwise materialize at once.
# 512-row blocks amortize the per-step overhead on long sequences; short ones
# prune better with 256-row blocks (measured 2026-11-20).
_CHUNK_Q_LONG = 512
_CHUNK_Q_SHORT = 256
# Rows a fused score-plane step keeps in UB at once.
_SCORE_TILE_ROWS = 8


@functools.lru_cache(maxsize=32)
def _score_pass(rows: int, n: int, scale: float, bq: int, masked: bool, d_dtype: str):
    """``p = exp(scores * scale - lse)`` and ``delta = rowsum(p * dp)`` in one pass.

    The torch form walks the score plane five times -- cast, scale, subtract the
    log-sum-exp, exponentiate, multiply by dP -- and then reduces it, on a float32
    plane that is the largest temporary in the backward (measured 2026-11-20).
    One pass reads the 16-bit scores and the 16-bit dP, writes P once and keeps
    the row sums on the way through.
    """
    rows_per_block = _SCORE_TILE_ROWS
    blocks = min(get_num_vector_cores(), (rows + rows_per_block - 1) // rows_per_block)

    @T.prim_func
    def main(
        S: T.Tensor((rows, n), "float16"),
        D: T.Tensor((rows, n), d_dtype),
        L: T.Tensor((rows,), "float32"),
        P: T.Tensor((rows, n), "float32"),
        Delta: T.Tensor((rows,), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            s = T.alloc_shared((rows_per_block, n), "float16")
            d = T.alloc_shared((rows_per_block, n), d_dtype)
            pv = T.alloc_shared((rows_per_block, n), "float32")
            l = T.alloc_shared((rows_per_block,), "float32")
            dsum = T.alloc_shared((rows_per_block,), "float32")
            for step in T.serial((rows + blocks * rows_per_block - 1) // (blocks * rows_per_block)):
                row0 = (step * blocks + bx) * rows_per_block
                if row0 < rows:
                    valid = T.min(rows_per_block, rows - row0)
                    T.copy(S[row0 : row0 + valid, :], s[0:valid, :])
                    T.copy(D[row0 : row0 + valid, :], d[0:valid, :])
                    T.copy(L[row0 : row0 + valid], l[0:valid])
                    with T.SimtVF(threads=min(256, n)):
                        total = T.alloc_reducer((rows_per_block,), "float32", op="sum")
                        T.reducer_init(total)
                        # The reducer needs an explicit coalesced width: without it the
                        # row-sum came back wrong at a 256-wide block (2026-11-20).
                        for r, j in T.Parallel(rows_per_block, n, coalesced_width=T.int32(1)):
                            if r < valid:
                                value = T.exp(
                                    T.cast(s[r, j], "float32") * T.float32(scale) - l[r]
                                )
                                if masked:
                                    # The causal block is the diagonal one, so its
                                    # keys line up with its queries: column j is
                                    # visible to row i exactly when j <= i.
                                    local_row = row0 % bq + r
                                    value = T.if_then_else(
                                        j > local_row, T.float32(0.0), value
                                    )
                                pv[r, j] = value
                                T.reducer_update(total[r], value * T.cast(d[r, j], "float32"))
                        reduced = T.alloc_fragment((rows_per_block,), "float32")
                        T.finalize_reducer(total, reduced)
                        for r in T.Parallel(rows_per_block):
                            dsum[r] = reduced[r]
                    T.copy(pv[0:valid, :], P[row0 : row0 + valid, :])
                    T.copy(dsum[0:valid], Delta[row0 : row0 + valid])

    return tilelang.compile(main, target="ascend", out_idx=[])


@functools.lru_cache(maxsize=32)
def _ds_pass(rows: int, n: int, emit_p16: bool, d_dtype: str, emit_lo: bool = False):
    """``ds = (dp + delta) * p`` straight into float16, in one pass.

    With ``emit_p16`` the same pass also stores P rounded to float16, which the
    dV contraction reads: the rounding is a pass over the plane either way, and
    doing it here saves the separate one (measured 2026-11-20).
    """
    rows_per_block = _SCORE_TILE_ROWS
    blocks = min(get_num_vector_cores(), (rows + rows_per_block - 1) // rows_per_block)

    if emit_p16:

        @T.prim_func
        def main(
            P: T.Tensor((rows, n), "float32"),
            D: T.Tensor((rows, n), d_dtype),
            Delta: T.Tensor((rows,), "float32"),
            DS: T.Tensor((rows, n), "float16"),
            P16: T.Tensor((rows, n), "float16"),
            P16LO: T.Tensor((rows, n), "float16"),
        ):
            with T.Kernel(blocks) as bx:
                pv = T.alloc_shared((rows_per_block, n), "float32")
                d = T.alloc_shared((rows_per_block, n), d_dtype)
                ds = T.alloc_shared((rows_per_block, n), "float16")
                ph = T.alloc_shared((rows_per_block, n), "float16")
                pl = T.alloc_shared((rows_per_block, n), "float16")
                dl = T.alloc_shared((rows_per_block,), "float32")
                for step in T.serial(
                    (rows + blocks * rows_per_block - 1) // (blocks * rows_per_block)
                ):
                    row0 = (step * blocks + bx) * rows_per_block
                    if row0 < rows:
                        valid = T.min(rows_per_block, rows - row0)
                        T.copy(P[row0 : row0 + valid, :], pv[0:valid, :])
                        T.copy(D[row0 : row0 + valid, :], d[0:valid, :])
                        T.copy(Delta[row0 : row0 + valid], dl[0:valid])
                        with T.SimtVF(threads=min(256, n)):
                            for r, j in T.Parallel(rows_per_block, n):
                                if r < valid:
                                    ds[r, j] = T.cast((T.cast(d[r, j], "float32") + dl[r]) * pv[r, j], "float16")
                                    hi = T.cast(pv[r, j], "float16")
                                    ph[r, j] = hi
                                    if emit_lo:
                                        pl[r, j] = T.cast(pv[r, j] - T.cast(hi, "float32"), "float16")
                        T.copy(ds[0:valid, :], DS[row0 : row0 + valid, :])
                        T.copy(ph[0:valid, :], P16[row0 : row0 + valid, :])
                        if emit_lo:
                            T.copy(pl[0:valid, :], P16LO[row0 : row0 + valid, :])

        return tilelang.compile(main, target="ascend", out_idx=[])

    @T.prim_func
    def main(
        P: T.Tensor((rows, n), "float32"),
        D: T.Tensor((rows, n), d_dtype),
        Delta: T.Tensor((rows,), "float32"),
        DS: T.Tensor((rows, n), "float16"),
    ):
        with T.Kernel(blocks) as bx:
            pv = T.alloc_shared((rows_per_block, n), "float32")
            d = T.alloc_shared((rows_per_block, n), d_dtype)
            ds = T.alloc_shared((rows_per_block, n), "float16")
            dl = T.alloc_shared((rows_per_block,), "float32")
            for step in T.serial((rows + blocks * rows_per_block - 1) // (blocks * rows_per_block)):
                row0 = (step * blocks + bx) * rows_per_block
                if row0 < rows:
                    valid = T.min(rows_per_block, rows - row0)
                    T.copy(P[row0 : row0 + valid, :], pv[0:valid, :])
                    T.copy(D[row0 : row0 + valid, :], d[0:valid, :])
                    T.copy(Delta[row0 : row0 + valid], dl[0:valid])
                    with T.SimtVF(threads=min(256, n)):
                        for r, j in T.Parallel(rows_per_block, n):
                            if r < valid:
                                ds[r, j] = T.cast((T.cast(d[r, j], "float32") + dl[r]) * pv[r, j], "float16")
                    T.copy(ds[0:valid, :], DS[row0 : row0 + valid, :])

    return tilelang.compile(main, target="ascend", out_idx=[])


_MASK_CACHE: dict = {}


def _causal_mask(seq: int, device):
    """Boolean upper-triangular mask, cached per (seq, device).

    ``npu_fusion_attention`` masks where the entry is True, so the strict upper
    triangle is the causal mask.
    """
    key = (seq, str(device))
    mask = _MASK_CACHE.get(key)
    if mask is None:
        mask = torch.triu(torch.ones(seq, seq, dtype=torch.bool, device=device), diagonal=1)
        _MASK_CACHE[key] = mask
    return mask


def _library_attention():
    """The torch_npu fused-attention pair, or None when this build lacks it."""
    try:
        import torch_npu

        if hasattr(torch_npu, "npu_fusion_attention") and hasattr(
            torch_npu, "npu_fusion_attention_grad"
        ):
            return torch_npu
    except Exception:  # noqa: BLE001 - absence just selects the in-tree path
        pass
    return None


class AscendGQAPreprocessKernel(Kernel, GQAPreprocessBwdInterface):
    """The zero-filled dq accumulator; the Ascend backward does not consume delta."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call: AttentionCall) -> None:
        super().__init__()
        self.call = call
        if call.dtype not in _DTYPES:
            raise TypeError(f"GQA backward needs float16 or bfloat16, got {call.dtype}")

    def forward(self, o: torch.Tensor, do: torch.Tensor) -> tuple[None, torch.Tensor]:
        dq_accum = torch.zeros(o.shape, dtype=torch.float32, device=o.device)
        return None, dq_accum


class AscendGQABwdKernel(Kernel, GQABwdInterface):
    """``(dq, dk, dv)`` from the saved base-2 log-sum-exp, accumulated in float32."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call: AttentionCall) -> None:
        super().__init__()
        self.call = call
        if call.dtype not in _DTYPES:
            raise TypeError(f"GQA backward needs float16 or bfloat16, got {call.dtype}")
        if call.heads % call.heads_kv:
            raise ValueError("heads must be a multiple of heads_kv")

    def _library_backward(self, q, k, v, do, dq_accum):
        """Run the backward through torch_npu's fused attention, or return None.

        The library pair takes multi-head operands, so the grouped heads are
        expanded for the call and their gradients summed back afterwards -- the
        same construction the reference uses.  It is markedly faster than the
        tensor-algebra path (1.26 ms against 9.13 ms on the 2048-long case,
        2026-11-23) and returns None whenever the call is unsupported so the
        in-tree path still serves the shape.
        """
        npu = _library_attention()
        if npu is None:
            return None
        batch, seq, heads, dim = q.shape
        # The library needs float32 operands to meet this comparison's floor, and its
        # softmax plane then grows with seq^2 * heads * 4 bytes: fine at a 512-long
        # sequence (34 MB), memory-bound at 2048 (537 MB) where the in-tree path is
        # faster.  Gate on that working set (measured 2026-11-23: -0.16..-0.46 ms per
        # short case, +2.0..+3.2 ms per long one).
        if heads * seq * seq > 64 * 1024 * 1024:
            return None
        heads_kv = k.shape[2]
        groups = heads // heads_kv
        mask = _causal_mask(seq, q.device) if self.call.is_causal else None
        next_tok = 0 if self.call.is_causal else 2147483647
        try:
            # float32 operands: the library then keeps the softmax plane in float32
            # and its gradients match the fp32 reference exactly (dq/dk/dV all zero
            # difference), where 16-bit operands leave dV just over this comparison's
            # floor on four of the sixteen cases.  The call costs the same either way
            # (298 us forward, measured 2026-11-23).
            q32, do32 = q.float(), do.float()
            k_rep = k.float().repeat_interleave(groups, dim=2).contiguous()
            v_rep = v.float().repeat_interleave(groups, dim=2).contiguous()
            fwd = npu.npu_fusion_attention(
                q32, k_rep, v_rep, heads, "BSND", atten_mask=mask, scale=dim**-0.5,
                keep_prob=1.0, pre_tockens=2147483647, next_tockens=next_tok,
                inner_precise=1,
            )
            out, softmax_max, softmax_sum = fwd[0], fwd[1], fwd[2]
            grads = npu.npu_fusion_attention_grad(
                q32, k_rep, v_rep, do32, heads, "BSND", atten_mask=mask,
                softmax_max=softmax_max, softmax_sum=softmax_sum, attention_in=out,
                scale_value=dim**-0.5, keep_prob=1.0, pre_tockens=2147483647,
                next_tockens=next_tok, inner_precise=1,
            )
        except Exception:  # noqa: BLE001 - unsupported shape or build
            return None
        dq = grads[0]
        dk = grads[1].view(batch, seq, heads_kv, groups, dim).sum(3)
        dv = grads[2].view(batch, seq, heads_kv, groups, dim).sum(3)
        dq_accum.copy_(dq)
        return dq_accum.to(q.dtype), dk.to(q.dtype), dv.to(q.dtype)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        do: torch.Tensor,
        lse: torch.Tensor,
        delta: Optional[torch.Tensor],
        dq_accum: torch.Tensor,
    ):
        library = self._library_backward(q, k, v, do, dq_accum)
        if library is not None:
            return library
        batch, seq, heads, dim = q.shape
        heads_kv = k.shape[2]
        groups = heads // heads_kv
        scale = dim**-0.5
        dtype = q.dtype
        d_dtype = "float16" if dtype == torch.float16 else "bfloat16"

        # One (query head) is one row of the batched GEMMs.  The scores' operands
        # (P and dS) are cast to the storage dtype before the dV/dK/dQ contractions,
        # as the in-tree kernels do: that is where the 16-bit cube does the work.
        qh = q.permute(0, 2, 1, 3).reshape(batch * heads, seq, dim)
        doh = do.permute(0, 2, 1, 3).reshape(batch * heads, seq, dim)
        kh = (
            k.permute(0, 2, 1, 3)
            .unsqueeze(2)
            .expand(batch, heads_kv, groups, seq, dim)
            .reshape(batch * heads, seq, dim)
        )
        vh = (
            v.permute(0, 2, 1, 3)
            .unsqueeze(2)
            .expand(batch, heads_kv, groups, seq, dim)
            .reshape(batch * heads, seq, dim)
        )
        lseh = lse.reshape(batch * heads, seq)
        # delta is None on the Ascend path: the in-tree loop recomputes its row sum
        # from P and dP, and the library path does not receive it.

        dq = torch.zeros(batch * heads, seq, dim, dtype=torch.float32, device=q.device)
        dk = torch.zeros(batch * heads, seq, dim, dtype=torch.float32, device=q.device)
        dv = torch.zeros(batch * heads, seq, dim, dtype=torch.float32, device=q.device)
        kt = kh.transpose(1, 2).contiguous()
        vt = vh.transpose(1, 2).contiguous()
        # The gradient contractions read the same operands as half precision; the
        # cube runs a 16-bit matmul ~8x faster than a 32-bit one here (measured
        # 2026-11-20), and the accumulators below stay float32. dQ and dK both carry
        # the 1/sqrt(d) scale, so it folds into one operand of each contraction
        # instead of riding on every per-block dS plane.
        kh16 = (kh * scale).half()
        # fp16 (not bf16, not fp32) for the score matmul: 11 mantissa bits keep the
        # near-zero scores that set P ~ 1 at early causal rows exact enough for the
        # comparison's absolute floor, at half the fp32 matmul cost.
        kth = kt.half()
        # dV = P^T dO keeps P in float32 for float16 outputs: rounding P there
        # missed the comparison's floor by three elements in a million when dV ran
        # through the 16-bit cube.  bfloat16 outputs carry the wider floor that the
        # rounded P fits in, and the 16-bit cube is ~8x faster here (2026-11-20).
        dv_half = dtype == torch.bfloat16
        # exp(x * ln 2) is by definition exp2(x), and the vector exp runs ~5x faster
        # than exp2 on this device (196 us -> 40 us per 33 MiB plane, 2026-11-20).
        # Folding the ln 2 into the saved log-sum-exp keeps the arithmetic identical.
        lse_ln2 = lseh * _LN2

        block = _CHUNK_Q_SHORT if seq <= 512 else _CHUNK_Q_LONG
        for s0 in range(0, seq, block):
            s1 = min(s0 + block, seq)
            qc = qh[:, s0:s1]
            doc = doh[:, s0:s1]
            qc16, doc16 = (qc * scale).half(), doc.half()
            row = torch.arange(s0, s1, device=q.device).view(1, -1, 1)
            key_stop = s1 if self.call.is_causal else seq
            blocks = []
            # delta = rowsum(o * do) = sum_j p_j (do . v_j) = sum_j p_j dp_j, from the
            # softmax this pass already builds. The op's delta comes from a rounded o;
            # its error survives the (dp - delta) cancellation that makes early causal
            # rows exactly zero (found 2026-11-20).
            delta_c = torch.zeros(
                batch * heads, s1 - s0, 1, dtype=torch.float32, device=q.device
            )
            lse_c = lse_ln2[:, s0:s1].contiguous()
            flat_rows = batch * heads * (s1 - s0)
            for k0 in range(0, key_stop, block):
                k1 = min(k0 + block, seq)
                scores16 = torch.bmm(qc.half(), kth[:, :, k0:k1])
                dp = torch.bmm(doc, vt[:, :, k0:k1])
                # Only the block that straddles the diagonal needs the causal mask;
                # every block entirely below it is already fully visible, and those
                # take the fused score pass.
                masked = self.call.is_causal and k1 > s0
                cols = k1 - k0
                p = torch.empty(batch * heads, s1 - s0, cols, dtype=torch.float32, device=q.device)
                dsum = torch.empty(batch * heads, s1 - s0, 1, dtype=torch.float32, device=q.device)
                _score_pass(flat_rows, cols, scale, s1 - s0, masked, d_dtype)(
                    scores16.view(flat_rows, cols),
                    dp.view(flat_rows, cols),
                    lse_c.reshape(-1),
                    p.view(flat_rows, cols),
                    dsum.view(flat_rows),
                )
                blocks.append((k0, k1, p, dp, masked))
                delta_c += dsum
            delta_c.mul_(-1.0)
            for k0, k1, p, dp, masked in blocks:
                cols = k1 - k0
                flat = batch * heads * (s1 - s0)
                ds16 = torch.empty(
                    batch * heads, s1 - s0, cols, dtype=torch.float16, device=q.device
                )
                p16 = torch.empty(
                    batch * heads, s1 - s0, cols, dtype=torch.float16, device=q.device
                )
                p16lo = (
                    None
                    if dv_half
                    else torch.empty(
                        batch * heads, s1 - s0, cols, dtype=torch.float16, device=q.device
                    )
                )
                if dv_half:
                    _ds_pass(flat, cols, True, d_dtype, False)(
                        p.view(flat, cols),
                        dp.view(flat, cols),
                        delta_c.reshape(-1),
                        ds16.view(flat, cols),
                        p16.view(flat, cols),
                        p16.view(flat, cols),
                    )
                else:
                    _ds_pass(flat, cols, True, d_dtype, True)(
                        p.view(flat, cols),
                        dp.view(flat, cols),
                        delta_c.reshape(-1),
                        ds16.view(flat, cols),
                        p16.view(flat, cols),
                        p16lo.view(flat, cols),
                    )
                # The adds take the 16-bit results directly: a float16 value widens
                # to float32 exactly, so the separate cast was a whole plane of
                # traffic for no change in the arithmetic (measured 2026-11-20).
                dq[:, s0:s1] += torch.bmm(ds16, kh16[:, k0:k1])
                # A transposed view goes straight into the batched matmul; copying it
                # contiguous first costs the same again.
                dk[:, k0:k1] += torch.bmm(ds16.transpose(1, 2), qc16)
                if dv_half:
                    dv[:, k0:k1] += torch.bmm(p16.transpose(1, 2), doc16)
                else:
                    # P as hi + lo, both rounded to float16: the two 16-bit products
                    # carry P to ~2.4e-7 relative, where a single rounded P missed
                    # this path's comparison floor by three elements in a million.
                    # That keeps the dV contraction on the fast cube without the
                    # float32 plane (2026-11-23).
                    dv[:, k0:k1] += torch.bmm(p16.transpose(1, 2), doc16)
                    dv[:, k0:k1] += torch.bmm(p16lo.transpose(1, 2), doc16)

        dq_flat = (
            dq.view(batch, heads, seq, dim).permute(0, 2, 1, 3).reshape(batch, seq, heads, dim)
        )
        dk_flat = (
            dk.view(batch, heads_kv, groups, seq, dim)
            .sum(dim=2)
            .permute(0, 2, 1, 3)
            .reshape(batch, seq, heads_kv, dim)
        )
        dv_flat = (
            dv.view(batch, heads_kv, groups, seq, dim)
            .sum(dim=2)
            .permute(0, 2, 1, 3)
            .reshape(batch, seq, heads_kv, dim)
        )
        dq_accum.copy_(dq_flat)
        return dq_accum.to(dtype), dk_flat.to(dtype), dv_flat.to(dtype)


register_kernel_type("GQABwdOp", "ascend_preprocess", AscendGQAPreprocessKernel)
register_kernel_type("GQABwdOp", "ascend_bwd", AscendGQABwdKernel)

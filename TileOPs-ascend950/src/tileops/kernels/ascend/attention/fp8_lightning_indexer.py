"""Ascend 950 FP8 lightning indexer, adapted to the team Kernel interface."""

import functools

import tilelang
import tilelang.ascend.language as T
import torch
import torch.nn.functional as F

from tileops.backend import register_kernel_type
from tileops.kernels.attention.fp8_lightning_indexer import (
    FP8LightningIndexerCall,
    FP8LightningIndexerFwdInterface,
)
from tileops.kernels.kernel_base import Kernel


@functools.lru_cache(maxsize=32)
def _scores(batch, seq, sk, heads, groups, dim):
    # The Cube yields one row of head scores per key. Each Vector subblock
    # reduces half the keys, keeping per-head scores out of global memory.
    bc, bh = 128, 64
    hg = heads // groups
    hp = (hg + bh - 1) // bh * bh
    kp = (sk + bc - 1) // bc * bc
    dp = (dim + 31) // 32 * 32
    mad = dp if dp <= 128 else (64 if dp % 64 == 0 else 32)
    nt = kp // bc
    query_jobs = batch * seq * groups
    splits = min(nt, max(1, (64 + query_jobs - 1) // query_jobs))
    jobs = query_jobs * splits
    grid = min(32, jobs)
    fp8 = "float8_e4m3fn"

    @T.prim_func
    def main(
        q: T.Tensor((batch, seq, groups, hp, dp), fp8),
        k: T.Tensor((batch, kp, groups, dp), fp8),
        scales: T.Tensor((batch, kp, groups), "float32"),
        weights: T.Tensor((seq, groups, hp), "float32"),
        starts: T.Tensor((seq,), "int32"),
        ends: T.Tensor((seq,), "int32"),
        output: T.Tensor((batch, seq, sk, groups), "float32"),
    ):
        with T.MixedKernel(grid) as (bx, sub):
            keys = T.alloc_l1((bc, dp), fp8)
            queries = T.alloc_l1((bh, dp), fp8)
            a = T.alloc_l0a((bc, mad), fp8)
            b = T.alloc_l0b((bh, mad), fp8)
            c = T.alloc_l0c((bc, bh), "float32")
            dots = T.alloc_shared((bc // 2, bh), "float32")
            w = T.alloc_shared((bh,), "float32")
            scale = T.alloc_shared((bc // 2,), "float32")
            sums = T.alloc_shared((bc // 2,), "float32")
            T.annotate_buffer_versions({keys: 2, a: 2, b: 2, c: 2, dots: 2, scale: 2, sums: 2})
            for job in T.serial(bx, jobs, grid):
                query_job = job // splits
                bi = query_job // (groups * seq)
                qi = query_job // groups % seq
                g = query_job % groups
                split = job % splits
                first = T.max(0, starts[qi])
                last = T.min(sk, ends[qi])
                first_tile = first // bc
                num_tiles = T.if_then_else(last > first, T.ceildiv(last, bc) - first_tile, 0)
                begin = first_tile + num_tiles * split // splits
                end = first_tile + num_tiles * (split + 1) // splits
                if hp == bh:
                    T.copy(q[bi, qi, g, :, :], queries)
                    T.copy(weights[qi, g, :], w)
                for key_tile in T.Pipelined(begin, end, num_stages=2):
                    start = key_tile * bc
                    T.copy(k[bi, start : start + bc, g, :], keys)
                    T.copy(
                        scales[
                            bi,
                            start + sub * (bc // 2) : start + (sub + 1) * (bc // 2),
                            g,
                        ],
                        scale,
                    )
                    for head_tile in T.serial(hp // bh):
                        h = head_tile * bh
                        if hp != bh:
                            T.copy(q[bi, qi, g, h : h + bh, :], queries)
                            T.copy(weights[qi, g, h : h + bh], w)
                        if dp == mad:
                            T.copy(keys, a)
                            T.copy(queries, b)
                            T.gemm(a, b, c, transpose_B=True, clear_accum=True)
                        else:
                            for j in T.serial(dp // mad):
                                col = j * mad
                                T.copy(keys[:, col : col + mad], a)
                                T.copy(queries[:, col : col + mad], b)
                                T.gemm(a, b, c, transpose_B=True, clear_accum=j == 0)
                        T.dual_copy(c, dots)
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            one = T.simd.pset(32, "PAT_VL1")
                            ws = T.simd.vld(w[0])
                            for row in T.serial(bc // 2):
                                z = T.simd.vmul(
                                    T.simd.vld(dots[row, 0]),
                                    T.simd.vld(scale[row], dist="BRC_B32"),
                                    mask,
                                )
                                val = T.simd.vcadd(
                                    T.simd.vmul(T.simd.vmaxs(z, T.float32(0), mask), ws, mask),
                                    mask,
                                )
                                if head_tile == 0:
                                    T.simd.vsts(sums[row], val, one, dist="ONEPT_B32")
                                else:
                                    prev = T.simd.vld(sums[row], dist="BRC_B32")
                                    T.simd.vsts(
                                        sums[row],
                                        T.simd.vadd(prev, val, one),
                                        one,
                                        dist="ONEPT_B32",
                                    )
                    with T.SimtVF(threads=64):
                        for r in T.Parallel(bc // 2):
                            pos = start + sub * (bc // 2) + r
                            if first <= pos and pos < last:
                                output[bi, qi, pos, g] = sums[r]

    return tilelang.compile(main, target="ascend", out_idx=[])


@functools.lru_cache(maxsize=32)
def _scores_queries(batch, seq, sk, heads, dim):
    bq, bc = 2, 256
    bm = bq * heads
    kp = (sk + bc - 1) // bc * bc
    jobs = batch * (seq // bq)
    grid = min(28, jobs)
    fp8 = "float8_e4m3fn"

    @T.prim_func
    def main(
        q: T.Tensor((batch, seq * heads, dim), fp8),
        k: T.Tensor((batch, kp, dim), fp8),
        scales: T.Tensor((batch, kp), "float32"),
        weights: T.Tensor((seq, heads), "float32"),
        starts: T.Tensor((seq,), "int32"),
        ends: T.Tensor((seq,), "int32"),
        output: T.Tensor((batch, seq, sk), "float32"),
    ):
        with T.MixedKernel(grid) as (bx, sub):
            T.set_mmad_direction("n")
            queries = T.alloc_l1((bm, dim), fp8)
            keys = T.alloc_l1((bc, dim), fp8)
            a = T.alloc_l0a((bm, dim), fp8)
            b = T.alloc_l0b((bc, dim), fp8)
            c = T.alloc_l0c((bm, bc), "float32")
            dots = T.alloc_shared((bm // 2, bc), "float32")
            w = T.alloc_shared((bq, heads), "float32")
            row_starts = T.alloc_shared((bq,), "int32")
            row_ends = T.alloc_shared((bq,), "int32")
            scale = T.alloc_shared((bc,), "float32")
            sums = T.alloc_shared((bq // 2, bc), "float32")
            T.annotate_buffer_versions({keys: 2, b: 2, c: 2, dots: 2, scale: 2, sums: 2})
            for job in T.serial(bx, jobs, grid):
                bi = job // (seq // bq)
                qi = job % (seq // bq) * bq
                first = T.alloc_var("int32")
                last = T.alloc_var("int32")
                first = sk
                last = 0
                for qoff in T.serial(bq):
                    lo = T.max(0, starts[qi + qoff])
                    hi = T.min(sk, ends[qi + qoff])
                    if lo < hi:
                        first = T.min(first, lo)
                        last = T.max(last, hi)
                begin = first // bc
                count = T.max(0, T.ceildiv(last, bc) - begin)
                T.copy(q[bi, qi * heads : (qi + bq) * heads, :], queries)
                T.copy(weights[qi : qi + bq, :], w)
                T.copy(starts[qi : qi + bq], row_starts)
                T.copy(ends[qi : qi + bq], row_ends)
                T.copy(queries, a)
                for key_tile in T.Pipelined(begin, begin + count, num_stages=2):
                    start = key_tile * bc
                    T.copy(k[bi, start : start + bc, :], keys)
                    T.copy(scales[bi, start : start + bc], scale)
                    T.copy(keys, b)
                    T.gemm(a, b, c, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                    T.dual_copy(c, dots, unit_flag_ctrl=3)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        partial = T.simd.alloc_local((bq // 2, bc // 64, 2), "float32")
                        sc = T.simd.alloc_local(bc // 64, "float32")
                        values = T.simd.alloc_local((2, bq // 2, bc // 64), "float32")
                        head_weights = T.simd.alloc_local((2, bq // 2), "float32")
                        for part in T.Unroll(bc // 64, explicit=True):
                            sc[part] = T.simd.vld(scale[part * 64])
                        for qr in T.Unroll(bq // 2, explicit=True):
                            for part in T.Unroll(bc // 64, explicit=True):
                                for u in T.Unroll(2, explicit=True):
                                    partial[qr, part, u] = T.simd.vdup(T.float32(0), "float32")
                        for hgroup in T.serial(heads // 2):
                            for lane in T.Unroll(2, explicit=True):
                                head = hgroup * 2 + lane
                                for qr in T.Unroll(bq // 2, explicit=True):
                                    head_weights[lane, qr] = T.simd.vld(
                                        w[sub * (bq // 2) + qr, head], dist="BRC_B32"
                                    )
                                    for part in T.Unroll(bc // 64, explicit=True):
                                        values[lane, qr, part] = T.simd.vld(
                                            dots[qr * heads + head, part * 64]
                                        )
                            for lane in T.Unroll(2, explicit=True):
                                for qr in T.Unroll(bq // 2, explicit=True):
                                    for part in T.Unroll(bc // 64, explicit=True):
                                        values[lane, qr, part] = T.simd.vmul(
                                            values[lane, qr, part], sc[part], mask
                                        )
                            for lane in T.Unroll(2, explicit=True):
                                for qr in T.Unroll(bq // 2, explicit=True):
                                    for part in T.Unroll(bc // 64, explicit=True):
                                        values[lane, qr, part] = T.simd.vmaxs(
                                            values[lane, qr, part], T.float32(0), mask
                                        )
                            for lane in T.Unroll(2, explicit=True):
                                for qr in T.Unroll(bq // 2, explicit=True):
                                    for part in T.Unroll(bc // 64, explicit=True):
                                        T.simd.vmula(
                                            partial[qr, part, lane],
                                            values[lane, qr, part],
                                            head_weights[lane, qr],
                                            mask,
                                        )
                        invalid = T.simd.vdup(T.float32(-float("inf")), "float32")
                        for qr in T.Unroll(bq // 2, explicit=True):
                            lo = T.simd.vld(row_starts[sub * (bq // 2) + qr], dist="BRC_B32")
                            hi = T.simd.vld(row_ends[sub * (bq // 2) + qr], dist="BRC_B32")
                            for part in T.Unroll(bc // 64, explicit=True):
                                acc = T.simd.vadd(partial[qr, part, 0], partial[qr, part, 1], mask)
                                pos = T.simd.vci(start + part * 64, "int32")
                                acc = T.simd.vsel(acc, invalid, T.simd.vcmp(pos, lo, mask, op="ge"))
                                acc = T.simd.vsel(acc, invalid, T.simd.vcmp(pos, hi, mask, op="lt"))
                                T.simd.vsts(sums[qr, part * 64], acc, mask)
                    for qr in T.serial(bq // 2):
                        out_q = qi + sub * (bq // 2) + qr
                        width = T.min(bc, sk - start)
                        T.copy(sums[qr, :width], output[bi, out_q, start : start + width])

    return tilelang.compile(main, target="ascend", out_idx=[])


class AscendFP8LightningIndexerKernel(Kernel, FP8LightningIndexerFwdInterface):
    """Ascend 950 FP8 index scores; C18 factories retain their measured implementation."""

    devices = frozenset({"npu"})
    supported_archs = None

    def __init__(self, call: FP8LightningIndexerCall):
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.clean_logits = call.clean_logits
        self.dtype = torch.float8_e4m3fn

    def forward(self, IndexQ, IndexK, IndexKScale, Weights, Starts, Ends):
        b, s, h, d = IndexQ.shape
        _, n, g, _ = IndexK.shape
        if not (b and s and n):
            return torch.empty((b, s, n, g), device=IndexQ.device, dtype=torch.float32)
        if g == 1 and h in (32, 64) and d in (64, 128) and s % 4 == 0:
            bc = 256
            kp = (n + bc - 1) // bc * bc
            key = IndexK
            scale = IndexKScale
            if n % bc:
                key = F.pad(key.view(torch.uint8), (0, 0, 0, 0, 0, (-n) % bc)).view(IndexK.dtype)
                scale = F.pad(scale, (0, 0, 0, (-n) % bc))
            shape = (b, s, n, 1)
            output = (
                torch.full(shape, -torch.inf, dtype=torch.float32, device=IndexQ.device)
                if self.clean_logits
                else torch.empty(shape, dtype=torch.float32, device=IndexQ.device)
            )
            _scores_queries(b, s, n, h, d)(
                IndexQ.reshape(b, s * h, d),
                key.reshape(b, kp, d),
                scale.reshape(b, kp),
                Weights,
                Starts,
                Ends,
                output.reshape(b, s, n),
            )
            return output
        hg = h // g
        q = IndexQ.reshape(b, s, g, hg, d)
        w = Weights.reshape(s, g, hg)
        key = IndexK
        scale = IndexKScale
        if d % 32 or hg % 64:
            q = F.pad(q.view(torch.uint8), (0, (-d) % 32, 0, (-hg) % 64)).view(IndexQ.dtype)
        if hg % 64:
            w = F.pad(w, (0, (-hg) % 64))
        if n % 128 or d % 32:
            key = F.pad(key.view(torch.uint8), (0, (-d) % 32, 0, 0, 0, (-n) % 128)).view(
                IndexK.dtype
            )
        if n % 128:
            scale = F.pad(scale, (0, 0, 0, (-n) % 128))
        shape = (b, s, n, g)
        output = (
            torch.full(shape, -torch.inf, dtype=torch.float32, device=IndexQ.device)
            if self.clean_logits
            else torch.empty(shape, dtype=torch.float32, device=IndexQ.device)
        )
        _scores(b, s, n, h, g, d)(q, key, scale, w, Starts, Ends, output)
        return output


register_kernel_type("FP8LightningIndexerFwdOp", "ascend", AscendFP8LightningIndexerKernel)

"""SSD baseline from the unmodified team repository at 7431a58."""

import functools

import tilelang
import tilelang.ascend.language as T

from tileops.kernels.kernel_base import Kernel
from tileops.kernels.mamba.call_spec import SSDChunkStateFwdInterface


@functools.lru_cache(maxsize=128)
def _contract(
    batch,
    heads,
    groups,
    m,
    n,
    k,
    dtype,
    out_dtype,
    grouped_a=False,
    grouped_b=False,
    causal=False,
):
    # A 64x64 output tile fits the accumulator while retaining enough independent Cube work.
    bm, bn, bk = 64, 64, 128
    mt, nt = (m + bm - 1) // bm, (n + bn - 1) // bn
    tiles = mt * (mt + 1) // 2 if causal else mt * nt
    blocks = min(32, batch * tiles)
    abatch = batch // heads * groups if grouped_a else batch
    bbatch = batch // heads * groups if grouped_b else batch

    def triangle_row(index):
        # Build an integer lookup expression: Cube scalar code has no sqrt intrinsic.
        row = T.int32(0)
        for candidate in range(1, mt):
            row = T.if_then_else(
                index >= candidate * (candidate + 1) // 2, candidate, row
            )
        return row

    @T.prim_func
    def main(
        A: T.Tensor((abatch, m, k), dtype),
        B: T.Tensor((bbatch, n, k), dtype),
        Y: T.Tensor((batch, m, n), out_dtype),
    ):
        with T.Kernel(blocks) as bx:
            a = T.alloc_l1((bm, bk), dtype)
            b = T.alloc_l1((bn, bk), dtype)
            a0 = T.alloc_l0a((bm, bk), dtype)
            b0 = T.alloc_l0b((bn, bk), dtype)
            acc = T.alloc_l0c((bm, bn), "float32")
            T.annotate_buffer_versions({a: 2, b: 2, a0: 2, b0: 2})
            for step in T.serial(T.ceildiv(batch * tiles, blocks)):
                work = step * blocks + bx
                if work < batch * tiles:
                    item = work // tiles
                    ai = (
                        item // heads * groups + item % heads // (heads // groups)
                        if grouped_a
                        else item
                    )
                    bi = (
                        item // heads * groups + item % heads // (heads // groups)
                        if grouped_b
                        else item
                    )
                    if causal:
                        # Enumerate lower-triangle tiles densely so every Cube core works.
                        tile_id = work % tiles
                        tile_row = triangle_row(tile_id)
                        row = tile_row * bm
                        col = (tile_id - tile_row * (tile_row + 1) // 2) * bn
                    else:
                        row, col = work // nt % mt * bm, work % nt * bn
                    mr, nr = T.min(bm, m - row), T.min(bn, n - col)
                    for ki in T.Pipelined(T.ceildiv(k, bk), num_stages=2):
                        kr = T.min(bk, k - ki * bk)
                        T.copy(
                            A[ai, row : row + mr, ki * bk : ki * bk + kr], a[:mr, :kr]
                        )
                        T.copy(
                            B[bi, col : col + nr, ki * bk : ki * bk + kr], b[:nr, :kr]
                        )
                        T.copy(a[:mr, :kr], a0[:mr, :kr])
                        T.copy(b[:nr, :kr], b0[:nr, :kr])
                        T.gemm(
                            a0[:mr, :kr],
                            b0[:nr, :kr],
                            acc[:mr, :nr],
                            transpose_B=True,
                            clear_accum=ki == 0,
                        )
                    T.copy(acc[:mr, :nr], Y[item, row : row + mr, col : col + nr])

    return tilelang.compile(main, target="ascend", out_idx=[2])


@functools.lru_cache(maxsize=64)
def _weighted_state(batch, chunks, chunk, heads, width, dtype, dt_dtype, segmented):
    total = batch * chunks * heads * width * chunk
    tile = 2048
    blocks = min(64, (total + tile - 1) // tile)

    @T.prim_func
    def main(
        X: T.Tensor((batch, chunks * chunk, heads, width), dtype),
        Dt: T.Tensor((batch, heads, chunks, chunk), dt_dtype),
        A: T.Tensor((batch, heads, chunks, chunk), "float32"),
        Seq: T.Tensor((batch, chunks * chunk), "int32"),
        Y: T.Tensor((total,), dtype),
    ):
        with T.Kernel(blocks) as bx:
            out = T.alloc_shared((tile,), dtype)
            for step in T.serial(T.ceildiv(total, blocks * tile)):
                start = (step * blocks + bx) * tile
                if start < total:
                    with T.SimtVF(threads=256):
                        for j in T.Parallel(tile, coalesced_width=T.int32(1)):
                            i = start + j
                            if i < total:
                                t, p = i % chunk, i // chunk % width
                                h, c = (
                                    i // (chunk * width) % heads,
                                    i // (chunk * width * heads) % chunks,
                                )
                                b = i // (chunk * width * heads * chunks)
                                weight = T.exp(
                                    T.min(A[b, h, c, chunk - 1] - A[b, h, c, t], 0)
                                ) * T.cast(Dt[b, h, c, t], "float32")
                                if segmented:
                                    last = Seq[b, c * chunk + chunk - 1]
                                    weight = T.if_then_else(
                                        last >= 0 and Seq[b, c * chunk + t] == last,
                                        weight,
                                        0,
                                    )
                                out[j] = T.cast(
                                    weight
                                    * T.cast(X[b, c * chunk + t, h, p], "float32"),
                                    dtype,
                                )
                    count = T.min(tile, total - start)
                    T.copy(out[:count], Y[start : start + count])

    return tilelang.compile(main, target="ascend", out_idx=[4])


class AscendSSDChunkStateKernel(Kernel, SSDChunkStateFwdInterface):
    """Form scaled input tiles and contract the chunk-end states on Cube cores."""

    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self._shape = (
            call.batch,
            call.num_chunks,
            call.chunk_len,
            call.n_heads,
            call.d_head,
            call.n_groups,
            call.d_state,
        )
        b, c, q, h, p, g, n = self._shape
        dtype = self.dtype_to_str(call.dtype)
        self._weight = _weighted_state(
            b, c, q, h, p, dtype, self.dtype_to_str(call.dt_dtype), call.has_seq_idx
        )
        self._dot = _contract(
            b * c * h, h, g, p, n, q, dtype, "float32", grouped_b=True
        )

    def forward(self, x, Bmat, dt, dA_cumsum, seq_idx):
        b, c, q, h, p, g, n = self._shape
        weighted = self._weight(x, dt, dA_cumsum, seq_idx).view(b * c * h, p, q)
        bp = (
            Bmat.view(b, c, q, g, n)
            .permute(0, 1, 3, 4, 2)
            .contiguous()
            .view(b * c * g, n, q)
        )
        return self._dot(weighted, bp).view(b, c, h, p, n)

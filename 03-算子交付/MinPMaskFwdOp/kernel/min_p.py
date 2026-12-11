"""Min-p filtering with retained rows and cooperative row reductions."""

import functools
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.sampling.call_spec import MinPMaskFwdInterface

__all__ = ["AscendMinPMaskKernel"]


@T.macro
def _maximum_tile(x, out, count, dtype: str):
    with T.SimdVF():
        mask = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        acc = T.simd.alloc_local(1, "float32")
        acc[0] = T.simd.vdup(-T.infinity("float32"), "float32")
        for j in T.serial((count + 63) // 64):
            valid = T.simd.update_mask(T.min(64, count - j * 64), 32)
            value = (
                T.simd.vld(x[j * 64])
                if dtype == "float32"
                else T.simd.vcvt(T.simd.vld(x[j * 64], dist="UNPK_B16"), "float32", part=0)
            )
            value = T.simd.vsel(value, T.simd.vdup(-T.infinity("float32"), "float32"), valid)
            acc[0] = T.simd.vmax(acc[0], value, mask)
        total = T.simd.vcmax(acc[0], mask)
        T.simd.vsts(out[0], total, one, extent=1)


@T.macro
def _mask_tile(x, y, m, p, count, chunks: int, dtype: str):
    with T.SimdVF():
        mask = T.simd.pset(32)
        acc = T.simd.alloc_local(1, "float32")
        acc[0] = T.simd.vdup(-T.infinity("float32"), "float32")
        for j in T.serial((chunks + 63) // 64):
            valid = T.simd.update_mask(T.min(64, chunks - j * 64), 32)
            value = T.simd.vsel(
                T.simd.vld(m[j * 64]), T.simd.vdup(-T.infinity("float32"), "float32"), valid
            )
            acc[0] = T.simd.vmax(acc[0], value, mask)
        maximum = T.simd.vdupv(T.simd.vcmax(acc[0], mask), mask)
        probability = T.simd.vld(p[0], dist="BRC_B32")
        threshold = T.simd.vadd(maximum, T.simd.vln(probability, mask, precision="ftz_false"), mask)
        if dtype != "float32":
            mask16 = T.simd.pset(16)
            # For representable x, x < t is exactly x < ceil_dtype(t).
            threshold16 = T.simd.vdupv(
                T.simd.vcvt(threshold, dtype, round="ROUND_C", sat=False, part=0), mask16
            )
            negative = T.simd.vdup(-T.infinity(dtype), dtype)
            for j in T.serial(T.uint16(0), T.uint16((count + 127) // 128)):
                raw = T.simd.vld(x[j * 128])
                removed = T.simd.vcmp(raw, threshold16, mask16, op="lt")
                # Keep retained values in their original representation.
                result = T.simd.vsel(negative, raw, removed)
                T.simd.vsts(y[j * 128], result, mask16, extent=128)
        else:
            for j in T.serial((count + 63) // 64):
                raw = T.simd.vld(x[j * 64])
                removed = T.simd.vcmp(raw, threshold, mask, op="lt")
                result = T.simd.vsel(T.simd.vdup(-T.infinity("float32"), "float32"), raw, removed)
                T.simd.vsts(y[j * 64], result, mask, extent=64)


@functools.lru_cache(maxsize=256)
def _maximum(batch, vocab, dtype, width):
    chunks = (vocab + width - 1) // width
    jobs = batch * chunks
    blocks = min(56, jobs)

    @T.prim_func
    def main(X: T.Tensor((batch, vocab), dtype), M: T.Tensor((batch, chunks), "float32")):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((width,), dtype)
            out = T.alloc_shared((8,), "float32")
            for step in T.serial(T.ceildiv(jobs, blocks)):
                job = step * blocks + bx
                if job < jobs:
                    row = job // chunks
                    chunk = job % chunks
                    start = chunk * width
                    count = T.min(width, vocab - start)
                    T.copy(X[row, start : start + count], x[:count])
                    _maximum_tile(x, out, count, dtype)
                    T.copy(out[:1], M[row, chunk : chunk + 1], l2_cache_ctrl="NORMAL_FV")

    return tilelang.compile(main, target="ascend", out_idx=[1])


@functools.lru_cache(maxsize=256)
def _mask(batch, vocab, dtype, width):
    chunks = (vocab + width - 1) // width
    padded = max(64, tilelang.next_power_of_2(chunks))
    jobs = batch * chunks
    blocks = min(56, jobs)

    @T.prim_func
    def main(
        X: T.Tensor((batch, vocab), dtype),
        P: T.Tensor((batch,), "float32"),
        M: T.Tensor((batch, chunks), "float32"),
        Y: T.Tensor((batch, vocab), dtype),
    ):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((width,), dtype)
            y = T.alloc_shared((width,), dtype)
            m = T.alloc_shared((padded,), "float32")
            p = T.alloc_shared((8,), "float32")
            for step in T.serial(T.ceildiv(jobs, blocks)):
                job = step * blocks + bx
                if job < jobs:
                    row = job // chunks
                    chunk = job % chunks
                    start = chunk * width
                    count = T.min(width, vocab - start)
                    T.copy(M[row, :], m[:chunks])
                    T.copy(P[row : row + 1], p[:1])
                    T.copy(X[row, start : start + count], x[:count])
                    _mask_tile(x, y, m, p, count, chunks, dtype)
                    T.copy(y[:count], Y[row, start : start + count], l2_cache_ctrl="NORMAL_FV")

    return tilelang.compile(main, target="ascend", out_idx=[3])


@T.macro
def _row_maximum_f32(x, state, count):
    with T.SimdVF():
        mask = T.simd.pset(32)
        acc = T.simd.alloc_local(1, "float32")
        acc[0] = T.simd.vld(state[0])
        for j in T.serial((count + 63) // 64):
            valid = T.simd.update_mask(T.min(64, count - j * 64), 32)
            value = T.simd.vld(x[j * 64])
            value = T.simd.vsel(value, T.simd.vdup(-T.infinity("float32"), "float32"), valid)
            acc[0] = T.simd.vmax(acc[0], value, mask)
        T.simd.vsts(state[0], acc[0], mask, extent=64)


@T.macro
def _row_maximum_tile(x, state, count, dtype: str):
    if dtype == "float32":
        _row_maximum_f32(x, state, count)
    else:
        with T.SimdVF():
            mask = T.simd.pset(16)
            acc = T.simd.alloc_local(4, dtype)
            for k in T.unroll(4):
                acc[k] = T.simd.vdup(-T.infinity(dtype), dtype)
            if count >= 512:
                for j in T.serial(T.uint16(0), T.uint16(T.max(1, count // 512))):
                    for k in T.unroll(4):
                        acc[k] = T.simd.vmax(acc[k], T.simd.vld(x[j * 512 + k * 128]), mask)
            for j in T.serial((count % 512 + 127) // 128):
                start = count // 512 * 512 + j * 128
                valid = T.simd.update_mask(T.min(128, count - start), 16)
                value = T.simd.vsel(
                    T.simd.vld(x[start]), T.simd.vdup(-T.infinity(dtype), dtype), valid
                )
                acc[0] = T.simd.vmax(acc[0], value, mask)
            acc[0] = T.simd.vmax(
                T.simd.vmax(acc[0], acc[1], mask), T.simd.vmax(acc[2], acc[3], mask), mask
            )
            full = T.simd.pset(32)
            even = T.simd.vcvt(acc[0], "float32", part=0)
            odd = T.simd.vcvt(acc[0], "float32", part=1)
            value = T.simd.vdupv(T.simd.vcmax(T.simd.vmax(even, odd, full), full), full)
            prior = T.simd.vld(state[0])
            T.simd.vsts(state[0], T.simd.vmax(prior, value, full), full, extent=64)


@functools.lru_cache(maxsize=256)
def _row_stream(batch, vocab, dtype):
    width = max(128, min(16384 if dtype == "float32" else 32768, tilelang.next_power_of_2(vocab)))
    chunks = (vocab + width - 1) // width
    blocks = min(56, batch)

    @T.prim_func
    def main(
        X: T.Tensor((batch, vocab), dtype),
        P: T.Tensor((batch,), "float32"),
        Y: T.Tensor((batch, vocab), dtype),
    ):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((width,), dtype)
            state = T.alloc_shared((64,), "float32")
            p = T.alloc_shared((8,), "float32")
            T.annotate_buffer_versions({x: 2, state: 1, p: 1})
            for step in T.serial(T.ceildiv(batch, blocks)):
                row = step * blocks + bx
                if row < batch:
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        T.simd.vsts(
                            state[0],
                            T.simd.vdup(-T.infinity("float32"), "float32"),
                            mask,
                            extent=64,
                        )
                    T.copy(P[row : row + 1], p[:1])
                    for chunk in T.Pipelined(chunks, num_stages=2):
                        start = chunk * width
                        count = T.min(width, vocab - start)
                        T.copy(X[row, start : start + count], x[:count])
                        _row_maximum_tile(x, state, count, dtype)
                    for chunk in T.Pipelined(chunks, num_stages=2):
                        start = chunk * width
                        count = T.min(width, vocab - start)
                        T.copy(X[row, start : start + count], x[:count])
                        _mask_tile(x, x, state, p, count, 64, dtype)
                        # Normal caching makes the output available in L2 to its consumer.
                        T.copy(x[:count], Y[row, start : start + count], l2_cache_ctrl="NORMAL_FV")

    return tilelang.compile(main, target="ascend", out_idx=[2])


@T.macro
def _fresh_maximum_f32(x, state, count, dtype: str):
    with T.SimdVF():
        mask = T.simd.pset(32)
        acc = T.simd.alloc_local(4, "float32")
        acc[0] = T.simd.vdup(-T.infinity("float32"), "float32")
        acc[1] = T.simd.vdup(-T.infinity("float32"), "float32")
        acc[2] = T.simd.vdup(-T.infinity("float32"), "float32")
        acc[3] = T.simd.vdup(-T.infinity("float32"), "float32")
        if count >= 256:
            for j in T.serial(T.uint16(0), T.uint16(T.max(1, count // 256))):
                for k in T.unroll(4):
                    value = (
                        T.simd.vld(x[j * 256 + k * 64])
                        if dtype == "float32"
                        else T.simd.vcvt(
                            T.simd.vld(x[j * 256 + k * 64], dist="UNPK_B16"), "float32", part=0
                        )
                    )
                    acc[k] = T.simd.vmax(acc[k], value, mask)
        for j in T.serial((count % 256 + 63) // 64):
            start = count // 256 * 256 + j * 64
            valid = T.simd.update_mask(T.min(64, count - start), 32)
            value = (
                T.simd.vld(x[start])
                if dtype == "float32"
                else T.simd.vcvt(T.simd.vld(x[start], dist="UNPK_B16"), "float32", part=0)
            )
            value = T.simd.vsel(value, T.simd.vdup(-T.infinity("float32"), "float32"), valid)
            acc[0] = T.simd.vmax(acc[0], value, mask)
        value = T.simd.vmax(
            T.simd.vmax(acc[0], acc[1], mask), T.simd.vmax(acc[2], acc[3], mask), mask
        )
        value = T.simd.vdupv(T.simd.vcmax(value, mask), mask)
        T.simd.vsts(state[0], value, mask, extent=64)


@T.macro
def _pair_maximum(x, state, count, dtype: str):
    if dtype == "float32":
        _row_maximum_f32(x, state, count)
    else:
        with T.SimdVF():
            mask = T.simd.pset(16)
            acc = T.simd.alloc_local(4, dtype)
            for k in T.unroll(4):
                acc[k] = T.simd.vdup(-T.infinity(dtype), dtype)
            if count >= 512:
                for j in T.serial(T.uint16(0), T.uint16(T.max(1, count // 512))):
                    for k in T.unroll(4):
                        acc[k] = T.simd.vmax(acc[k], T.simd.vld(x[j * 512 + k * 128]), mask)
            for j in T.serial((count % 512 + 127) // 128):
                start = count // 512 * 512 + j * 128
                valid = T.simd.update_mask(T.min(128, count - start), 16)
                value = T.simd.vsel(
                    T.simd.vld(x[start]), T.simd.vdup(-T.infinity(dtype), dtype), valid
                )
                acc[0] = T.simd.vmax(acc[0], value, mask)
            acc[0] = T.simd.vmax(
                T.simd.vmax(acc[0], acc[1], mask), T.simd.vmax(acc[2], acc[3], mask), mask
            )
            full = T.simd.pset(32)
            even = T.simd.vcvt(acc[0], "float32", part=0)
            odd = T.simd.vcvt(acc[0], "float32", part=1)
            value = T.simd.vdupv(T.simd.vcmax(T.simd.vmax(even, odd, full), full), full)
            T.simd.vsts(state[0], value, full, extent=64)


@functools.lru_cache(maxsize=256)
def _row_pair(batch, vocab, dtype):
    per_core = (vocab + 511) // 512 * 256
    blocks = min(28, batch)

    @T.prim_func
    def main(
        X: T.Tensor((batch, vocab), dtype),
        P: T.Tensor((batch,), "float32"),
        M: T.Tensor((batch, 16), "float32"),
        Y: T.Tensor((batch, vocab), dtype),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            x = T.alloc_shared((per_core,), dtype)
            state = T.alloc_shared((64,), "float32")
            m = T.alloc_shared((64,), "float32")
            p = T.alloc_shared((8,), "float32")
            # The paired AIV launch uses no Cube arithmetic.
            with T.Cube():
                T.ascend_set_flag("MTE1_M", 0)
                T.ascend_wait_flag("MTE1_M", 0)
            with T.Vector():
                for step in T.serial(T.ceildiv(batch, blocks)):
                    row = step * blocks + bx
                    if row < batch:
                        start = sid * per_core
                        count = T.max(0, T.min(per_core, vocab - start))
                        if dtype == "float32":
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                T.simd.vsts(
                                    state[0],
                                    T.simd.vdup(-T.infinity("float32"), "float32"),
                                    full,
                                    extent=64,
                                )
                        T.copy(P[row : row + 1], p[:1])
                        if count > 0:
                            T.copy(
                                X[row, start : start + count],
                                x[:count],
                                l2_cache_ctrl="NOTALLOC_KEEP",
                            )
                            T.ascend_set_flag("MTE2_V", 0)
                            T.ascend_wait_flag("MTE2_V", 0)
                            T.ascend_pipe_barrier("PIPE_V")
                            _pair_maximum(x, state, count, dtype)
                        if dtype == "float32":
                            T.ascend_pipe_barrier("PIPE_V")
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                maximum = T.simd.vdupv(
                                    T.simd.vcmax(T.simd.vld(state[0]), full), full
                                )
                                T.simd.vsts(state[0], maximum, full, extent=64)
                        T.ascend_set_flag("V_MTE3", 0)
                        T.ascend_wait_flag("V_MTE3", 0)
                        T.copy(state[:8], M[row, sid * 8 : sid * 8 + 8], l2_cache_ctrl="NORMAL_FV")
                        T.ascend_cross_core_set_flag(1, "PIPE_MTE3", 8)
                        T.ascend_cross_core_wait_flag(1, "PIPE_MTE2", 8)
                        T.copy(M[row, :16], m[:16])
                        T.ascend_set_flag("MTE2_V", 0)
                        T.ascend_wait_flag("MTE2_V", 0)
                        if count > 0:
                            _mask_tile(x, x, m, p, count, 16, dtype)
                            T.ascend_set_flag("V_MTE3", 0)
                            T.ascend_wait_flag("V_MTE3", 0)
                            T.copy(
                                x[:count], Y[row, start : start + count], l2_cache_ctrl="NORMAL_FV"
                            )
                        T.ascend_set_flag("MTE3_MTE2", 0)
                        T.ascend_wait_flag("MTE3_MTE2", 0)

    return tilelang.compile(
        main,
        target="ascend",
        out_idx=[3],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
    )


@functools.lru_cache(maxsize=256)
def _global_retained(batch, vocab, dtype):
    cores = min(56, batch * (24 if dtype == "float32" else 12))
    chunks = cores // batch
    width = (vocab + chunks * 256 - 1) // (chunks * 256) * 256
    partials = chunks * 8
    padded = max(64, tilelang.next_power_of_2(partials))
    # Mode-0 synchronization requires every participating AIV to be scheduled.
    # Keep this batch-scheduling annotation local to the cooperative kernel.
    prelude = (
        "#undef __mix__\n#define __mix__(a,b) __attribute__((core_ratio(a,b))) __schedmode__(1)\n"
    )

    @T.prim_func
    def main(
        X: T.Tensor((batch, vocab), dtype),
        P: T.Tensor((batch,), "float32"),
        M: T.Tensor((batch, partials), "float32"),
        Y: T.Tensor((batch, vocab), dtype),
    ):
        with T.MixedKernel(cores // 2, sids=2, prelude=prelude) as (bx, sid):
            x = T.alloc_shared((width,), dtype)
            state = T.alloc_shared((64,), "float32")
            m = T.alloc_shared((padded,), "float32")
            p = T.alloc_shared((8,), "float32")
            # The paired AIV launch uses no Cube arithmetic.
            with T.Cube():
                T.ascend_set_flag("MTE1_M", 0)
                T.ascend_wait_flag("MTE1_M", 0)
            with T.Vector():
                job = bx * 2 + sid
                row = job // chunks
                chunk = job % chunks
                start = chunk * width
                count = T.max(0, T.min(width, vocab - start))
                if job < batch * chunks:
                    if count == 0:
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            T.simd.vsts(
                                state[0],
                                T.simd.vdup(-T.infinity("float32"), "float32"),
                                full,
                                extent=64,
                            )
                    T.copy(P[row : row + 1], p[:1])
                    if count > 0:
                        T.copy(
                            X[row, start : start + count], x[:count], l2_cache_ctrl="NOTALLOC_KEEP"
                        )
                        T.ascend_set_flag("MTE2_V", 0)
                        T.ascend_wait_flag("MTE2_V", 0)
                        T.ascend_pipe_barrier("PIPE_V")
                        if dtype == "float32":
                            _fresh_maximum_f32(x, state, count, dtype)
                        else:
                            _pair_maximum(x, state, count, dtype)
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    T.copy(state[:8], M[row, chunk * 8 : chunk * 8 + 8], l2_cache_ctrl="NORMAL_FV")
                T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 8)
                T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 8)
                if job < batch * chunks and count > 0:
                    T.copy(M[row, :partials], m[:partials])
                    T.ascend_set_flag("MTE2_V", 0)
                    T.ascend_wait_flag("MTE2_V", 0)
                    _mask_tile(x, x, m, p, count, partials, dtype)
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    T.copy(x[:count], Y[row, start : start + count], l2_cache_ctrl="NORMAL_FV")
                    T.ascend_set_flag("MTE3_MTE2", 0)
                    T.ascend_wait_flag("MTE3_MTE2", 0)

    return tilelang.compile(
        main,
        target="ascend",
        out_idx=[3],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
    )


@T.macro
def _single_low(x, p, count, dtype: str):
    with T.SimdVF():
        mask = T.simd.pset(16)
        acc = T.simd.alloc_local(4, dtype)
        for k in T.unroll(4):
            acc[k] = T.simd.vdup(-T.infinity(dtype), dtype)
        if count >= 512:
            for j in T.serial(T.uint16(0), T.uint16(T.max(1, count // 512))):
                for k in T.unroll(4):
                    acc[k] = T.simd.vmax(acc[k], T.simd.vld(x[j * 512 + k * 128]), mask)
        for j in T.serial((count % 512 + 127) // 128):
            start = count // 512 * 512 + j * 128
            valid = T.simd.update_mask(T.min(128, count - start), 16)
            value = T.simd.vsel(T.simd.vld(x[start]), T.simd.vdup(-T.infinity(dtype), dtype), valid)
            acc[0] = T.simd.vmax(acc[0], value, mask)
        acc[0] = T.simd.vmax(
            T.simd.vmax(acc[0], acc[1], mask), T.simd.vmax(acc[2], acc[3], mask), mask
        )
        full = T.simd.pset(32)
        even = T.simd.vcvt(acc[0], "float32", part=0)
        odd = T.simd.vcvt(acc[0], "float32", part=1)
        value = T.simd.vdupv(T.simd.vcmax(T.simd.vmax(even, odd, full), full), full)
        probability = T.simd.vld(p[0], dist="BRC_B32")
        threshold = T.simd.vadd(value, T.simd.vln(probability, full, precision="ftz_false"), full)
        threshold16 = T.simd.vdupv(
            T.simd.vcvt(threshold, dtype, round="ROUND_C", sat=False, part=0), mask
        )
        negative = T.simd.vdup(-T.infinity(dtype), dtype)
        for j in T.serial(T.uint16(0), T.uint16((count + 127) // 128)):
            raw = T.simd.vld(x[j * 128])
            removed = T.simd.vcmp(raw, threshold16, mask, op="lt")
            result = T.simd.vsel(negative, raw, removed)
            T.simd.vsts(x[j * 128], result, mask, extent=128)


@functools.lru_cache(maxsize=256)
def _single_row(batch, vocab, dtype):
    width = (vocab + 127) // 128 * 128
    blocks = min(56, batch)

    @T.prim_func
    def main(
        X: T.Tensor((batch, vocab), dtype),
        P: T.Tensor((batch,), "float32"),
        Y: T.Tensor((batch, vocab), dtype),
    ):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((width,), dtype)
            p = T.alloc_shared((8,), "float32")
            T.annotate_buffer_versions({x: 2, p: 2})
            for step in T.Pipelined(T.ceildiv(batch, blocks), num_stages=2):
                row = step * blocks + bx
                if row < batch:
                    T.copy(P[row : row + 1], p[:1])
                    T.copy(X[row, :], x[:vocab])
                    _single_low(x, p, vocab, dtype)
                    T.copy(x[:vocab], Y[row, :], l2_cache_ctrl="NORMAL_FV")

    return tilelang.compile(main, target="ascend", out_idx=[2])


@functools.lru_cache(maxsize=256)
def _row_prefetch(batch, vocab, dtype, slab, width):
    kept = slab * 4
    if vocab < kept:
        return _row_stream(batch, vocab, dtype)
    chunks = (vocab - kept + width - 1) // width
    blocks = (batch + (batch + 55) // 56 - 1) // ((batch + 55) // 56)

    @T.prim_func
    def main(
        X: T.Tensor((batch, vocab), dtype),
        P: T.Tensor((batch,), "float32"),
        Y: T.Tensor((batch, vocab), dtype),
    ):
        with T.Kernel(blocks) as bx:
            h0 = T.alloc_shared((slab,), dtype)
            h1 = T.alloc_shared((slab,), dtype)
            h2 = T.alloc_shared((slab,), dtype)
            h3 = T.alloc_shared((slab,), dtype)
            x = T.alloc_shared((width,), dtype)
            state = T.alloc_shared((64,), "float32")
            p = T.alloc_shared((8,), "float32")
            T.annotate_buffer_versions({x: 2, h0: 1, h1: 1, h2: 1, h3: 1, state: 1, p: 1})
            for step in T.serial(T.ceildiv(batch, blocks)):
                row = step * blocks + bx
                if row < batch:
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        T.simd.vsts(
                            state[0],
                            T.simd.vdup(-T.infinity("float32"), "float32"),
                            mask,
                            extent=64,
                        )
                    T.copy(P[row : row + 1], p[:1])
                    T.copy(X[row, :slab], h0, l2_cache_ctrl="NOTALLOC_KEEP")
                    T.copy(X[row, slab : slab * 2], h1, l2_cache_ctrl="NOTALLOC_KEEP")
                    _row_maximum_tile(h0, state, slab, dtype)
                    T.copy(X[row, slab * 2 : slab * 3], h2, l2_cache_ctrl="NOTALLOC_KEEP")
                    _row_maximum_tile(h1, state, slab, dtype)
                    T.copy(X[row, slab * 3 : slab * 4], h3, l2_cache_ctrl="NOTALLOC_KEEP")
                    _row_maximum_tile(h2, state, slab, dtype)
                    _row_maximum_tile(h3, state, slab, dtype)
                    for chunk in T.Pipelined(chunks, num_stages=2):
                        start = kept + chunk * width
                        count = T.min(width, vocab - start)
                        T.copy(X[row, start : start + count], x[:count])
                        _row_maximum_tile(x, state, count, dtype)
                    _mask_tile(h0, h0, state, p, slab, 64, dtype)
                    T.copy(h0, Y[row, :slab], l2_cache_ctrl="NORMAL_FV")
                    _mask_tile(h1, h1, state, p, slab, 64, dtype)
                    T.copy(h1, Y[row, slab : slab * 2], l2_cache_ctrl="NORMAL_FV")
                    _mask_tile(h2, h2, state, p, slab, 64, dtype)
                    T.copy(h2, Y[row, slab * 2 : slab * 3], l2_cache_ctrl="NORMAL_FV")
                    _mask_tile(h3, h3, state, p, slab, 64, dtype)
                    T.copy(h3, Y[row, slab * 3 : slab * 4], l2_cache_ctrl="NORMAL_FV")
                    for chunk in T.Pipelined(chunks, num_stages=2):
                        start = kept + chunk * width
                        count = T.min(width, vocab - start)
                        T.copy(X[row, start : start + count], x[:count])
                        _mask_tile(x, x, state, p, count, 64, dtype)
                        T.copy(x[:count], Y[row, start : start + count], l2_cache_ctrl="NORMAL_FV")

    return tilelang.compile(main, target="ascend", out_idx=[2])


class MinPMaskImplementation:
    def __init__(self, batch, vocab, dtype):
        self.batch = batch
        self.vocab = vocab
        self.dtype = dtype
        self.row_kernel = None
        self.pair_kernel = None
        self.global_kernel = None
        if not self.batch:
            return
        dtype = str(self.dtype).split(".")[-1]
        capacity = 60928 if self.dtype == torch.float32 else 121856
        cores = min(56, self.batch * (24 if self.dtype == torch.float32 else 12))
        chunks = cores // self.batch
        # Select by row size and available parallel rows, independent of input values.
        if self.batch >= 8 and self.dtype != torch.float32 and 0 < self.vocab <= 32768:
            self.row_kernel = _single_row(self.batch, self.vocab, dtype)
        elif self.batch <= 32 and 8192 <= self.vocab <= chunks * capacity:
            self.global_chunks = chunks
            self.global_kernel = _global_retained(self.batch, self.vocab, dtype)
        elif 8 <= self.batch <= 64 and 4096 <= self.vocab <= 2 * capacity:
            self.pair_kernel = _row_pair(self.batch, self.vocab, dtype)
        elif self.batch >= 8:
            if self.dtype != torch.float32 and self.vocab >= 98304:
                if self.vocab <= 131072:
                    slab, width = (27648, 6144) if dtype == "float16" else (26624, 8192)
                    self.row_kernel = _row_prefetch(self.batch, self.vocab, dtype, slab, width)
                else:
                    self.row_kernel = _row_prefetch(self.batch, self.vocab, dtype, 22528, 16384)
            else:
                self.row_kernel = _row_stream(self.batch, self.vocab, dtype)
        else:
            width = min(
                8192, max(1024, tilelang.next_power_of_2(self.vocab * min(self.batch, 64) // 64))
            )
            self.maximum = _maximum(self.batch, self.vocab, dtype, width)
            self.mask = _mask(self.batch, self.vocab, dtype, width)

    def forward(self, logits, min_p):
        if not self.batch:
            return torch.empty_like(logits)
        if self.global_kernel is not None:
            workspace = torch.empty(
                (self.batch, self.global_chunks * 8), device=logits.device, dtype=torch.float32
            )
            return self.global_kernel(logits, min_p, workspace)
        if self.pair_kernel is not None:
            workspace = torch.empty((self.batch, 16), device=logits.device, dtype=torch.float32)
            return self.pair_kernel(logits, min_p, workspace)
        if self.row_kernel is not None:
            return self.row_kernel(logits, min_p)
        return self.mask(logits, min_p, self.maximum(logits))


def build(batch, vocab, dtype):
    return MinPMaskImplementation(batch, vocab, dtype)


class AscendMinPMaskKernel(Kernel, MinPMaskFwdInterface):
    devices: ClassVar[frozenset[str]] = frozenset({"npu"})

    @classmethod
    def refusal(cls, call):
        if call.batch * call.vocab > 2**31 - 1:
            return "logit offsets require B * V <= 2**31 - 1"
        if call.batch and call.vocab > 2**28:
            return "unified-buffer partial maxima require V <= 2**28"
        return None

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call
        self.implementation = build(call.batch, call.vocab, call.dtype)

    def forward(self, logits, min_p):
        return self.implementation.forward(logits, min_p)


register_kernel_type("MinPMaskFwdOp", "ascend", AscendMinPMaskKernel)

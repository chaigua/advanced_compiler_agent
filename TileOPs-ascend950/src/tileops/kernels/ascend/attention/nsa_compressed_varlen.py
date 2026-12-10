"""Ascend attention over the closed compressed chunks of each packed request."""

import functools
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.layout import make_ascend_compact_nz_layout
from tvm import tirx

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.attention.nsa_common import (
    calibrated_cube_blocks,
    check_inputs,
)
from tileops.kernels.attention.call_spec import NSACall, NSACompressedFwdInterface
from tileops.kernels.kernel_base import Kernel, vector_aligned

__all__ = ["AscendNSACompressedFwdVarlenKernel"]

VECTOR_LANES = 64

# The three compressed manifest call configurations, in the dtypes they run in.
# ``refusal`` reads the same table.
_CONFIGURATIONS = (
    (8, 8192, 256, 32, 2, 128, 128, 32, 0.08838834764831845, torch.float16),
    (4, 4096, 128, 32, 2, 128, 128, 32, 0.08838834764831845, torch.float16),
    (2, 1024, 33, 32, 2, 128, 128, 32, 0.08838834764831845, torch.bfloat16),
)


def normalize_cast_rows(rows: int, width: int, dtype: str):
    """Normalize dense FP32 rows and pack each result into its storage dtype.

    Each denominator is a single FP32 value. Broadcast loads read that value
    alone, and packed stores write exactly 64 half-sized elements per chunk.
    Nonpositive denominators produce zeros without evaluating an invalid divide.
    """
    if rows <= 0 or width not in (VECTOR_LANES, 2 * VECTOR_LANES):
        raise ValueError("normalization requires positive rows and a width of 64 or 128")
    if dtype not in ("float16", "bfloat16"):
        raise ValueError("normalization output must be float16 or bfloat16")

    @T.macro
    def macro(src, denominator, dst):
        with T.SimdVF():
            mask = T.simd.pset(32, "PAT_ALL")
            zero = T.simd.vdup(T.float32(0.0), "float32", mask)
            one = T.simd.vdup(T.float32(1.0), "float32", mask)
            for row in T.serial(rows):
                divisor = T.simd.vld(denominator[row], dist="BRC_B32")
                positive = T.simd.vcmps(divisor, T.float32(0.0), mask, op="gt")
                safe_divisor = T.simd.vsel(divisor, one, positive)
                for chunk in T.serial(width // VECTOR_LANES):
                    values = T.simd.vld(src[row, chunk * VECTOR_LANES])
                    normalized = T.simd.vdiv(values, safe_divisor, mask, precision="exact")
                    normalized = T.simd.vsel(normalized, zero, positive)
                    converted = T.simd.vcvt(normalized, dtype, mask, round="ROUND_R", sat=False)
                    T.simd.vsts(
                        dst[row, chunk * VECTOR_LANES],
                        converted,
                        mask,
                        dist="PK_B32",
                        extent=VECTOR_LANES,
                    )

    return macro


def _make_nsa_compressed_varlen_fast_kernel(
    heads,
    heads_kv,
    dim_k,
    dim_v,
    block_size,
    scale,
    dtype,
    num_blocks,
):
    assert heads == 32 and heads_kv == 2 and dim_k == 128 and dim_v == 128
    token_tile = 8
    head_tile = token_tile * heads
    vector_rows = head_tile // 2
    local_tokens = token_tile // 2
    keys_per_head = 32
    key_tile = keys_per_head * heads_kv
    tokens = T.dynamic("tokens")
    batch = T.dynamic("batch")
    chunk_num = T.dynamic("chunk_num")
    output_quant = 16 if dtype == "bfloat16" else 1

    @T.macro
    def softmax_joint(scores, probabilities, lse_values, valid):
        with T.SimdVF():
            full = T.simd.pset(32, "PAT_ALL")
            half_mask = T.simd.pset(16, "PAT_VL64")
            lane = T.simd.vci(0, "int32")
            bit = T.simd.vand(lane, T.simd.vdup(T.int32(16), "int32", full), full)
            first_head = T.simd.vcmps(bit, T.int32(0), full, op="eq")
            zero = T.simd.vdup(T.float32(0.0), "float32", full)
            for group in T.serial(vector_rows // 64):
                ptr0 = T.simd.make_ubuf_ptr(
                    T.access_ptr(probabilities[0, group * 64], "w", key_tile + 1, 64), dtype
                )
                ptr1 = T.simd.make_ubuf_ptr(
                    T.access_ptr(
                        probabilities[keys_per_head, group * 64], "w", keys_per_head + 1, 64
                    ),
                    dtype,
                )
                maximum = T.simd.alloc_var("float32")
                maximum = T.simd.vdup(-T.infinity("float32"), "float32", full)
                for key in T.serial(valid):
                    score0 = T.simd.vld(scores[key, group * 64])
                    score1 = T.simd.vld(scores[key + keys_per_head, group * 64])
                    scaled = T.simd.vmuls(T.simd.vsel(score0, score1, first_head), scale, full)
                    maximum = T.simd.vmax(maximum, scaled, full)
                total = T.simd.alloc_var("float32")
                total = T.simd.vdup(T.float32(0.0), "float32", full)
                for key in T.serial(valid):
                    score0 = T.simd.vld(scores[key, group * 64])
                    score1 = T.simd.vld(scores[key + keys_per_head, group * 64])
                    scaled = T.simd.vmuls(T.simd.vsel(score0, score1, first_head), scale, full)
                    probability = T.simd.vexpdif(scaled, maximum, full)
                    total = T.simd.vadd(total, probability, full)
                logarithm = T.simd.vln(total, full, precision="ftz_true")
                logsumexp = T.simd.vadd(maximum, logarithm, full)
                T.simd.vsts(lse_values[group * 64], logsumexp, full, dist="NORM_B32", extent=64)
                inverse = T.simd.vdiv(
                    T.simd.vdup(T.float32(1.0), "float32", full), total, full, precision="ftz_true"
                )
                for key in T.serial(valid):
                    score0 = T.simd.vld(scores[key, group * 64])
                    score1 = T.simd.vld(scores[key + keys_per_head, group * 64])
                    scaled = T.simd.vmuls(T.simd.vsel(score0, score1, first_head), scale, full)
                    probability = T.simd.vmul(T.simd.vexpdif(scaled, maximum, full), inverse, full)
                    p0 = T.simd.vsel(probability, zero, first_head)
                    p1 = T.simd.vsel(zero, probability, first_head)
                    converted0 = T.simd.vcvt(p0, dtype, full, round="ROUND_R", sat=False, part=0)
                    converted1 = T.simd.vcvt(p1, dtype, full, round="ROUND_R", sat=False, part=0)
                    packed0 = T.simd.vpack(T.reinterpret(converted0, "uint32x64"), part=0)
                    packed1 = T.simd.vpack(T.reinterpret(converted1, "uint32x64"), part=0)
                    ptr0 = T.simd.vsstb(
                        T.reinterpret(packed0, dtype + "x128"),
                        ptr0,
                        T.int32(((key_tile + 1) << 16) | 1),
                        half_mask,
                        update=True,
                    )
                    ptr1 = T.simd.vsstb(
                        T.reinterpret(packed1, dtype + "x128"),
                        ptr1,
                        T.int32(((key_tile + 1) << 16) | 1),
                        half_mask,
                        update=True,
                    )
                zeros = T.reinterpret(T.simd.vdup(T.uint32(0), "uint32"), dtype + "x128")
                for key in T.serial(valid, keys_per_head):  # noqa: B007 - pointer-updating TIR loop
                    ptr0 = T.simd.vsstb(
                        zeros, ptr0, T.int32(((key_tile + 1) << 16) | 1), half_mask, update=True
                    )
                    ptr1 = T.simd.vsstb(
                        zeros, ptr1, T.int32(((key_tile + 1) << 16) | 1), half_mask, update=True
                    )

    @T.macro
    def store_lse(values, lse, begin, count):
        with T.SimtVF(threads=64):
            for row in T.Parallel(vector_rows):
                token = row % local_tokens
                head = row // local_tokens
                if token < count:
                    lse[begin + token, head] = T.cast(values[token * heads + head], dtype)

    @T.prim_func
    def nsa_compressed_joint(
        q: T.Tensor((tokens, heads, dim_k), dtype),
        k_cmp: T.Tensor((chunk_num, heads_kv, dim_k), dtype),
        v_cmp: T.Tensor((chunk_num, heads_kv, dim_v), dtype),
        offsets: T.Tensor((batch + 1,), "int32"),
        chunk_offsets: T.Tensor((batch + 1,), "int32"),
        token_indices: T.Tensor((tokens, 2), "int32"),
        output: T.Tensor((tokens, heads, dim_v), dtype),
        lse: T.Tensor((tokens, heads), dtype),
    ):
        with T.MixedKernel(num_blocks, sids=2) as (bx, sid):
            q_flat = T.reshape(q, (tokens * heads, dim_k))
            q_l1 = T.alloc_l1((head_tile, dim_k), dtype)
            k_l1 = T.alloc_l1((key_tile, dim_k), dtype)
            v_l1 = T.alloc_l1((key_tile, dim_v), dtype)
            p_l1 = T.alloc_l1((key_tile, head_tile), dtype)
            q_l0 = T.alloc_l0b((2, head_tile // 4, dim_k), dtype)
            k_l0 = T.alloc_l0a((key_tile, dim_k), dtype)
            p_l0 = T.alloc_l0a((head_tile, key_tile), dtype)
            v_l0 = T.alloc_l0b((dim_v, key_tile), dtype)
            scores_l0c = T.alloc_l0c((key_tile, head_tile), "float32")
            value_l0c = T.alloc_l0c((head_tile, dim_v), "float32")
            keys = T.alloc_shared((keys_per_head, dim_k), dtype)
            values = T.alloc_shared((keys_per_head, dim_v), dtype)
            scores = T.alloc_shared((key_tile, vector_rows), "float32")
            probabilities = T.alloc_shared((key_tile + 1, vector_rows), dtype)
            T.annotate_layout({probabilities: make_ascend_compact_nz_layout(probabilities)})
            result = T.alloc_shared((vector_rows, dim_v), dtype)
            result_tokens = T.reshape(result, (local_tokens, heads, dim_v))
            lse_values = T.alloc_shared((vector_rows,), "float32")
            T.annotate_buffer_versions(
                {
                    q_l1: 1,
                    k_l1: 1,
                    v_l1: 1,
                    p_l1: 1,
                    q_l0: 1,
                    k_l0: 1,
                    p_l0: 1,
                    v_l0: (2, "iteration"),
                    scores_l0c: 1,
                    value_l0c: 1,
                    keys: 1,
                    values: 1,
                    scores: (2, "iteration"),
                    probabilities: 1,
                    result: 1,
                    lse_values: 1,
                }
            )
            core = bx
            for request in T.serial(batch):
                begin = offsets[request]
                length = offsets[request + 1] - begin
                if length <= block_size * keys_per_head:
                    if core < T.ceildiv(T.min(length, block_size - 1), token_tile):
                        token = begin + core * token_tile
                        count = T.min(token_tile, T.min(length, block_size - 1) - core * token_tile)
                        with T.SimdVF():
                            full = T.simd.pset(16, "PAT_ALL")
                            zero = T.reinterpret(T.simd.vdup(T.uint32(0), "uint32"), dtype + "x128")
                            for row in T.serial(vector_rows):
                                T.simd.vsts(
                                    result[row, 0], zero, full, dist="NORM_B16", extent=dim_v
                                )
                            rows = T.simd.pset(32, "PAT_ALL")
                            empty_lse = T.simd.vdup(T.float32(0.0), "float32", rows)
                            for group in T.serial(vector_rows // 64):
                                T.simd.vsts(
                                    lse_values[group * 64],
                                    empty_lse,
                                    rows,
                                    dist="NORM_B32",
                                    extent=64,
                                )
                        output_begin = token + sid * local_tokens
                        output_count = T.max(0, T.min(local_tokens, count - sid * local_tokens))
                        if output_count > 0:
                            T.copy(
                                result_tokens[:output_count, :, :],
                                output[output_begin : output_begin + output_count, :, :],
                            )
                            store_lse(lse_values, lse, output_begin, output_count)
                    tasks = T.ceildiv(T.max(0, length - block_size + 1), token_tile)
                    for step in T.Pipelined(
                        T.ceildiv(tasks, num_blocks),
                        num_stages=2,
                        annotations={"enable_offset": True},
                    ):
                        task = step * num_blocks + core
                        if task < tasks:
                            token = begin + block_size - 1 + task * token_tile
                            count = T.min(token_tile, length - block_size + 1 - task * token_tile)
                            closed = 1 + task // (block_size // token_tile)
                            chunk_begin = chunk_offsets[request]
                            with T.Stage(0):
                                T.copy(
                                    q_flat[token * heads : (token + count) * heads, :],
                                    q_l1[: count * heads, :],
                                )
                                with T.SimdVF():
                                    full = T.simd.pset(16, "PAT_ALL")
                                    zero = T.reinterpret(
                                        T.simd.vdup(T.uint32(0), "uint32"), dtype + "x128"
                                    )
                                    for row in T.serial(closed, keys_per_head):
                                        T.simd.vsts(
                                            keys[row, 0], zero, full, dist="NORM_B16", extent=dim_k
                                        )
                                        T.simd.vsts(
                                            values[row, 0],
                                            zero,
                                            full,
                                            dist="NORM_B16",
                                            extent=dim_v,
                                        )
                                T.copy(
                                    k_cmp[chunk_begin : chunk_begin + closed, sid, :],
                                    keys[:closed, :],
                                )
                                T.copy(
                                    v_cmp[chunk_begin : chunk_begin + closed, sid, :],
                                    values[:closed, :],
                                )
                                T.dual_copy(keys, k_l1)
                                T.dual_copy(values, v_l1)
                                T.copy(v_l1, v_l0, transpose=True)
                                T.copy(k_l1, k_l0)
                                T.copy(q_l1[: head_tile // 4, :], q_l0[0, :, :])
                                T.gemm(
                                    k_l0,
                                    q_l0[0, :, :],
                                    scores_l0c[:, : head_tile // 4],
                                    transpose_B=True,
                                    clear_accum=True,
                                )
                                T.copy(
                                    q_l1[1 * (head_tile // 4) : 2 * (head_tile // 4), :],
                                    q_l0[1, :, :],
                                )
                                T.call_intrin(
                                    "void",
                                    tirx.op.Op.get("tl.ascend_mad"),
                                    T.access_ptr(
                                        scores_l0c[0, 1 * (head_tile // 4)],
                                        "w",
                                        key_tile,
                                        head_tile // 4,
                                    ),
                                    T.access_ptr(k_l0[0, 0], "r", key_tile, dim_k),
                                    T.access_ptr(q_l0[1, 0, 0], "r", 1, head_tile // 4, dim_k),
                                    key_tile,
                                    dim_k,
                                    head_tile // 4,
                                    0,
                                    1,
                                    0,
                                    True,
                                )
                                T.copy(
                                    q_l1[2 * (head_tile // 4) : 3 * (head_tile // 4), :],
                                    q_l0[0, :, :],
                                )
                                T.call_intrin(
                                    "void",
                                    tirx.op.Op.get("tl.ascend_mad"),
                                    T.access_ptr(
                                        scores_l0c[0, 2 * (head_tile // 4)],
                                        "w",
                                        key_tile,
                                        head_tile // 4,
                                    ),
                                    T.access_ptr(k_l0[0, 0], "r", key_tile, dim_k),
                                    T.access_ptr(q_l0[0, 0, 0], "r", 1, head_tile // 4, dim_k),
                                    key_tile,
                                    dim_k,
                                    head_tile // 4,
                                    0,
                                    1,
                                    0,
                                    True,
                                )
                                T.copy(
                                    q_l1[3 * (head_tile // 4) : 4 * (head_tile // 4), :],
                                    q_l0[1, :, :],
                                )
                                T.call_intrin(
                                    "void",
                                    tirx.op.Op.get("tl.ascend_mad"),
                                    T.access_ptr(
                                        scores_l0c[0, 3 * (head_tile // 4)],
                                        "w",
                                        key_tile,
                                        head_tile // 4,
                                    ),
                                    T.access_ptr(k_l0[0, 0], "r", key_tile, dim_k),
                                    T.access_ptr(q_l0[1, 0, 0], "r", 1, head_tile // 4, dim_k),
                                    key_tile,
                                    dim_k,
                                    head_tile // 4,
                                    0,
                                    1,
                                    0,
                                    True,
                                )
                                T.dual_copy(scores_l0c, scores)
                            with T.Stage(1):
                                softmax_joint(scores, probabilities, lse_values, closed)
                                T.dual_copy(probabilities[:key_tile, :], p_l1)
                                T.copy(p_l1, p_l0, transpose=True)
                                T.gemm(p_l0, v_l0, value_l0c, transpose_B=True, clear_accum=True)
                                T.call_intrin(
                                    "void",
                                    tirx.op.Op.get("tl.ascend_copy_matrix_cc_to_gm"),
                                    T.access_ptr(output[token, 0, 0], "w", count, heads, dim_v),
                                    T.access_ptr(value_l0c[0, 0], "r", head_tile, dim_v),
                                    0,
                                    dim_v,
                                    count * heads,
                                    dim_v,
                                    head_tile,
                                    0,
                                    0,
                                    0,
                                    output_quant,
                                    0,
                                    0,
                                    1,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                )
                                output_begin = token + sid * local_tokens
                                output_count = T.max(
                                    0, T.min(local_tokens, count - sid * local_tokens)
                                )
                                store_lse(lse_values, lse, output_begin, output_count)

    return nsa_compressed_joint


def _make_nsa_compressed_varlen_two_kernel(
    heads,
    heads_kv,
    dim_k,
    dim_v,
    block_size,
    scale,
    dtype,
    num_blocks,
):
    assert heads == 32 and heads_kv == 2 and dim_k == 128 and dim_v == 128
    token_tile = 8
    head_tile = token_tile * heads
    vector_rows = head_tile // 2
    local_tokens = token_tile // 2
    keys_per_head = 32
    key_tile = keys_per_head * heads_kv
    tokens = T.dynamic("tokens")
    batch = T.dynamic("batch")
    chunk_num = T.dynamic("chunk_num")
    output_quant = 16 if dtype == "bfloat16" else 1

    @T.macro
    def softmax_joint(scores, probabilities, lse_values, valid):
        with T.SimdVF():
            full = T.simd.pset(32, "PAT_ALL")
            half_mask = T.simd.pset(16, "PAT_VL64")
            lane = T.simd.vci(0, "int32")
            bit = T.simd.vand(lane, T.simd.vdup(T.int32(16), "int32", full), full)
            first_head = T.simd.vcmps(bit, T.int32(0), full, op="eq")
            zero = T.simd.vdup(T.float32(0.0), "float32", full)
            for group in T.serial(vector_rows // 64):
                ptr0 = T.simd.make_ubuf_ptr(
                    T.access_ptr(probabilities[0, group * 64], "w", key_tile + 1, 64), dtype
                )
                ptr1 = T.simd.make_ubuf_ptr(
                    T.access_ptr(
                        probabilities[keys_per_head, group * 64], "w", keys_per_head + 1, 64
                    ),
                    dtype,
                )
                maximum = T.simd.alloc_var("float32")
                maximum = T.simd.vdup(-T.infinity("float32"), "float32", full)
                for key in T.serial(valid):
                    score0 = T.simd.vld(scores[key, group * 64])
                    score1 = T.simd.vld(scores[key + keys_per_head, group * 64])
                    scaled = T.simd.vmuls(T.simd.vsel(score0, score1, first_head), scale, full)
                    maximum = T.simd.vmax(maximum, scaled, full)
                total = T.simd.alloc_var("float32")
                total = T.simd.vdup(T.float32(0.0), "float32", full)
                for key in T.serial(valid):
                    score0 = T.simd.vld(scores[key, group * 64])
                    score1 = T.simd.vld(scores[key + keys_per_head, group * 64])
                    scaled = T.simd.vmuls(T.simd.vsel(score0, score1, first_head), scale, full)
                    probability = T.simd.vexpdif(scaled, maximum, full)
                    total = T.simd.vadd(total, probability, full)
                logarithm = T.simd.vln(total, full, precision="ftz_true")
                logsumexp = T.simd.vadd(maximum, logarithm, full)
                T.simd.vsts(lse_values[group * 64], logsumexp, full, dist="NORM_B32", extent=64)
                inverse = T.simd.vdiv(
                    T.simd.vdup(T.float32(1.0), "float32", full), total, full, precision="ftz_true"
                )
                for key in T.serial(valid):
                    score0 = T.simd.vld(scores[key, group * 64])
                    score1 = T.simd.vld(scores[key + keys_per_head, group * 64])
                    scaled = T.simd.vmuls(T.simd.vsel(score0, score1, first_head), scale, full)
                    probability = T.simd.vmul(T.simd.vexpdif(scaled, maximum, full), inverse, full)
                    p0 = T.simd.vsel(probability, zero, first_head)
                    p1 = T.simd.vsel(zero, probability, first_head)
                    converted0 = T.simd.vcvt(p0, dtype, full, round="ROUND_R", sat=False, part=0)
                    converted1 = T.simd.vcvt(p1, dtype, full, round="ROUND_R", sat=False, part=0)
                    packed0 = T.simd.vpack(T.reinterpret(converted0, "uint32x64"), part=0)
                    packed1 = T.simd.vpack(T.reinterpret(converted1, "uint32x64"), part=0)
                    ptr0 = T.simd.vsstb(
                        T.reinterpret(packed0, dtype + "x128"),
                        ptr0,
                        T.int32(((key_tile + 1) << 16) | 1),
                        half_mask,
                        update=True,
                    )
                    ptr1 = T.simd.vsstb(
                        T.reinterpret(packed1, dtype + "x128"),
                        ptr1,
                        T.int32(((key_tile + 1) << 16) | 1),
                        half_mask,
                        update=True,
                    )
                zeros = T.reinterpret(T.simd.vdup(T.uint32(0), "uint32"), dtype + "x128")
                for key in T.serial(valid, keys_per_head):  # noqa: B007 - pointer-updating TIR loop
                    ptr0 = T.simd.vsstb(
                        zeros, ptr0, T.int32(((key_tile + 1) << 16) | 1), half_mask, update=True
                    )
                    ptr1 = T.simd.vsstb(
                        zeros, ptr1, T.int32(((key_tile + 1) << 16) | 1), half_mask, update=True
                    )

    @T.macro
    def store_lse(values, lse, begin, count):
        with T.SimtVF(threads=64):
            for row in T.Parallel(vector_rows):
                token = row % local_tokens
                head = row // local_tokens
                if token < count:
                    lse[begin + token, head] = T.cast(values[token * heads + head], dtype)

    @T.prim_func
    def nsa_compressed_joint_two(
        q: T.Tensor((tokens, heads, dim_k), dtype),
        k_cmp: T.Tensor((chunk_num, heads_kv, dim_k), dtype),
        v_cmp: T.Tensor((chunk_num, heads_kv, dim_v), dtype),
        offsets: T.Tensor((batch + 1,), "int32"),
        chunk_offsets: T.Tensor((batch + 1,), "int32"),
        token_indices: T.Tensor((tokens, 2), "int32"),
        output: T.Tensor((tokens, heads, dim_v), dtype),
        lse: T.Tensor((tokens, heads), dtype),
    ):
        with T.MixedKernel(num_blocks, sids=2) as (bx, sid):
            q_flat = T.reshape(q, (tokens * heads, dim_k))
            q_l1 = T.alloc_l1((head_tile, dim_k), dtype)
            k_l1 = T.alloc_l1((key_tile, dim_k), dtype)
            v_l1 = T.alloc_l1((key_tile, dim_v), dtype)
            p_l1 = T.alloc_l1((key_tile, head_tile), dtype)
            q_l0 = T.alloc_l0b((2, head_tile // 4, dim_k), dtype)
            k_l0 = T.alloc_l0a((key_tile, dim_k), dtype)
            p_l0 = T.alloc_l0a((head_tile, key_tile), dtype)
            v_l0 = T.alloc_l0b((dim_v, key_tile), dtype)
            scores_l0c = T.alloc_l0c((key_tile, head_tile), "float32")
            value_l0c = T.alloc_l0c((head_tile, dim_v), "float32")
            keys = T.alloc_shared((keys_per_head, dim_k), dtype)
            values = T.alloc_shared((keys_per_head, dim_v), dtype)
            scores = T.alloc_shared((key_tile, vector_rows), "float32")
            probabilities = T.alloc_shared((key_tile + 1, vector_rows), dtype)
            T.annotate_layout({probabilities: make_ascend_compact_nz_layout(probabilities)})
            result = T.alloc_shared((vector_rows, dim_v), dtype)
            result_tokens = T.reshape(result, (local_tokens, heads, dim_v))
            lse_values = T.alloc_shared((vector_rows,), "float32")
            T.annotate_buffer_versions(
                {
                    q_l1: 1,
                    k_l1: 1,
                    v_l1: 1,
                    p_l1: 1,
                    q_l0: 1,
                    k_l0: 1,
                    p_l0: 1,
                    v_l0: (2, "iteration"),
                    scores_l0c: 1,
                    value_l0c: 1,
                    keys: 1,
                    values: 1,
                    scores: (2, "iteration"),
                    probabilities: 1,
                    result: 1,
                    lse_values: 1,
                }
            )
            core = bx
            for request in T.serial(batch):
                begin = offsets[request]
                length = offsets[request + 1] - begin
                if length <= block_size * keys_per_head:  # noqa: SIM102 - preserve nested TIR conditions
                    if core < T.ceildiv(T.min(length, block_size - 1), token_tile):
                        token = begin + core * token_tile
                        count = T.min(token_tile, T.min(length, block_size - 1) - core * token_tile)
                        with T.SimdVF():
                            full = T.simd.pset(16, "PAT_ALL")
                            zero = T.reinterpret(T.simd.vdup(T.uint32(0), "uint32"), dtype + "x128")
                            for row in T.serial(vector_rows):
                                T.simd.vsts(
                                    result[row, 0], zero, full, dist="NORM_B16", extent=dim_v
                                )
                            rows = T.simd.pset(32, "PAT_ALL")
                            empty_lse = T.simd.vdup(T.float32(0.0), "float32", rows)
                            for group in T.serial(vector_rows // 64):
                                T.simd.vsts(
                                    lse_values[group * 64],
                                    empty_lse,
                                    rows,
                                    dist="NORM_B32",
                                    extent=64,
                                )
                        output_begin = token + sid * local_tokens
                        output_count = T.max(0, T.min(local_tokens, count - sid * local_tokens))
                        if output_count > 0:
                            T.copy(
                                result_tokens[:output_count, :, :],
                                output[output_begin : output_begin + output_count, :, :],
                            )
                            store_lse(lse_values, lse, output_begin, output_count)
            length_a = offsets[1] - offsets[0]
            length_b = offsets[2] - offsets[1]
            tasks_a = T.alloc_var(
                "int32",
                init=T.if_then_else(
                    length_a <= block_size * keys_per_head,
                    T.ceildiv(T.max(0, length_a - block_size + 1), token_tile),
                    0,
                ),
            )
            tasks_b = T.alloc_var(
                "int32",
                init=T.if_then_else(
                    length_b <= block_size * keys_per_head,
                    T.ceildiv(T.max(0, length_b - block_size + 1), token_tile),
                    0,
                ),
            )
            total_tasks = T.alloc_var("int32", init=tasks_a + tasks_b)
            for step in T.Pipelined(
                T.ceildiv(total_tasks, num_blocks),
                num_stages=2,
                annotations={"enable_offset": True},
            ):
                global_task = step * num_blocks + bx
                if global_task < total_tasks:
                    with T.Stage(0):
                        request0 = T.alloc_var(
                            "int32", init=T.if_then_else(global_task < tasks_a, 0, 1)
                        )
                        task0 = T.alloc_var(
                            "int32",
                            init=T.if_then_else(
                                global_task < tasks_a, global_task, global_task - tasks_a
                            ),
                        )
                        begin0 = offsets[request0]
                        length0 = offsets[request0 + 1] - begin0
                        token0 = begin0 + block_size - 1 + task0 * token_tile
                        count0 = T.min(token_tile, length0 - block_size + 1 - task0 * token_tile)
                        closed0 = 1 + task0 // (block_size // token_tile)
                        chunk_begin0 = chunk_offsets[request0]
                        T.copy(
                            q_flat[token0 * heads : (token0 + count0) * heads, :],
                            q_l1[: count0 * heads, :],
                        )
                        with T.SimdVF():
                            full = T.simd.pset(16, "PAT_ALL")
                            zero = T.reinterpret(T.simd.vdup(T.uint32(0), "uint32"), dtype + "x128")
                            for row in T.serial(closed0, keys_per_head):
                                T.simd.vsts(keys[row, 0], zero, full, dist="NORM_B16", extent=dim_k)
                                T.simd.vsts(
                                    values[row, 0], zero, full, dist="NORM_B16", extent=dim_v
                                )
                        T.copy(
                            k_cmp[chunk_begin0 : chunk_begin0 + closed0, sid, :], keys[:closed0, :]
                        )
                        T.copy(
                            v_cmp[chunk_begin0 : chunk_begin0 + closed0, sid, :],
                            values[:closed0, :],
                        )
                        T.dual_copy(keys, k_l1)
                        T.dual_copy(values, v_l1)
                        T.copy(v_l1, v_l0, transpose=True)
                        T.copy(k_l1, k_l0)
                        T.copy(q_l1[: head_tile // 4, :], q_l0[0, :, :])
                        T.gemm(
                            k_l0,
                            q_l0[0, :, :],
                            scores_l0c[:, : head_tile // 4],
                            transpose_B=True,
                            clear_accum=True,
                        )
                        T.copy(q_l1[1 * (head_tile // 4) : 2 * (head_tile // 4), :], q_l0[1, :, :])
                        T.call_intrin(
                            "void",
                            tirx.op.Op.get("tl.ascend_mad"),
                            T.access_ptr(
                                scores_l0c[0, 1 * (head_tile // 4)], "w", key_tile, head_tile // 4
                            ),
                            T.access_ptr(k_l0[0, 0], "r", key_tile, dim_k),
                            T.access_ptr(q_l0[1, 0, 0], "r", 1, head_tile // 4, dim_k),
                            key_tile,
                            dim_k,
                            head_tile // 4,
                            0,
                            1,
                            0,
                            True,
                        )
                        T.copy(q_l1[2 * (head_tile // 4) : 3 * (head_tile // 4), :], q_l0[0, :, :])
                        T.call_intrin(
                            "void",
                            tirx.op.Op.get("tl.ascend_mad"),
                            T.access_ptr(
                                scores_l0c[0, 2 * (head_tile // 4)], "w", key_tile, head_tile // 4
                            ),
                            T.access_ptr(k_l0[0, 0], "r", key_tile, dim_k),
                            T.access_ptr(q_l0[0, 0, 0], "r", 1, head_tile // 4, dim_k),
                            key_tile,
                            dim_k,
                            head_tile // 4,
                            0,
                            1,
                            0,
                            True,
                        )
                        T.copy(q_l1[3 * (head_tile // 4) : 4 * (head_tile // 4), :], q_l0[1, :, :])
                        T.call_intrin(
                            "void",
                            tirx.op.Op.get("tl.ascend_mad"),
                            T.access_ptr(
                                scores_l0c[0, 3 * (head_tile // 4)], "w", key_tile, head_tile // 4
                            ),
                            T.access_ptr(k_l0[0, 0], "r", key_tile, dim_k),
                            T.access_ptr(q_l0[1, 0, 0], "r", 1, head_tile // 4, dim_k),
                            key_tile,
                            dim_k,
                            head_tile // 4,
                            0,
                            1,
                            0,
                            True,
                        )
                        T.dual_copy(scores_l0c, scores)
                    with T.Stage(1):
                        request1 = T.alloc_var(
                            "int32", init=T.if_then_else(global_task < tasks_a, 0, 1)
                        )
                        task1 = T.alloc_var(
                            "int32",
                            init=T.if_then_else(
                                global_task < tasks_a, global_task, global_task - tasks_a
                            ),
                        )
                        begin1 = offsets[request1]
                        length1 = offsets[request1 + 1] - begin1
                        token1 = begin1 + block_size - 1 + task1 * token_tile
                        count1 = T.min(token_tile, length1 - block_size + 1 - task1 * token_tile)
                        closed1 = 1 + task1 // (block_size // token_tile)
                        chunk_begin1 = chunk_offsets[request1]  # noqa: F841 - retain the validated TIR source
                        softmax_joint(scores, probabilities, lse_values, closed1)
                        T.dual_copy(probabilities[:key_tile, :], p_l1)
                        T.copy(p_l1, p_l0, transpose=True)
                        T.gemm(p_l0, v_l0, value_l0c, transpose_B=True, clear_accum=True)
                        T.call_intrin(
                            "void",
                            tirx.op.Op.get("tl.ascend_copy_matrix_cc_to_gm"),
                            T.access_ptr(output[token1, 0, 0], "w", count1, heads, dim_v),
                            T.access_ptr(value_l0c[0, 0], "r", head_tile, dim_v),
                            0,
                            dim_v,
                            count1 * heads,
                            dim_v,
                            head_tile,
                            0,
                            0,
                            0,
                            output_quant,
                            0,
                            0,
                            1,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                        )
                        output_begin = token1 + sid * local_tokens
                        output_count = T.max(0, T.min(local_tokens, count1 - sid * local_tokens))
                        store_lse(lse_values, lse, output_begin, output_count)

    return nsa_compressed_joint_two


def _make_nsa_compressed_varlen_long_kernel(
    heads: int,
    heads_kv: int,
    dim_k: int,
    dim_v: int,
    block_size: int,
    scale: float,
    dtype: str,
    num_blocks: int,
):
    """Batch adjacent tokens sharing one closed KV prefix over dynamic packed lengths.

    Only the model constants are compile-time here: ``tokens``, ``batch`` and
    ``chunk_num`` are dynamic, so a single binary serves every request mix.  The
    grid and the step count are runtime values, and the per-task guard keeps the
    tail empty rather than specialized.
    """
    assert heads_kv > 0 and heads % heads_kv == 0
    assert heads // heads_kv % 16 == 0
    assert dim_k in (64, 128) and dim_v in (64, 128)
    assert block_size > 0 and num_blocks > 0
    assert dtype in ("float16", "bfloat16")
    token_tile = 8
    head_tile = 16 * token_tile
    vector_rows = head_tile // 2
    key_tile = 32
    softmax_tile = 64
    head_groups = heads // heads_kv // 16
    token_tasks = heads_kv * head_groups
    tokens = T.dynamic("tokens")
    batch = T.dynamic("batch")
    chunk_num = T.dynamic("chunk_num")
    grid = num_blocks
    normalize_rows = normalize_cast_rows(vector_rows, dim_v, dtype)

    @T.macro
    def softmax_simd(scores, maximum, alpha, block_sum, probabilities, valid, first, single_tile):
        with T.SimdVF():
            full = T.simd.pset(32, "PAT_ALL")
            probability_mask = T.simd.pset(16, "PAT_VL64")
            probability_ptr = T.simd.make_ubuf_ptr(
                T.access_ptr(probabilities[0, 0], "w", key_tile + 1, vector_rows), dtype
            )
            block_max = T.simd.alloc_var("float32")
            block_max = T.simd.vdup(-T.infinity("float32"), "float32", full)
            for row in T.serial(valid):
                scaled = T.simd.vmuls(T.simd.vld(scores[row, 0]), scale, full)
                T.simd.vsts(scores[row, 0], scaled, full, dist="NORM_B32", extent=vector_rows)
                block_max = T.simd.vmax(block_max, scaled, full)
            T.simd.mem_bar("VST_VLD")
            row_max = T.simd.alloc_var("float32")
            row_max = block_max
            if not first:
                previous_max = T.simd.vld(maximum[0])
                row_max = T.simd.vmax(previous_max, block_max, full)
                factor = T.simd.vexpdif(previous_max, row_max, full)
                T.simd.vsts(alpha[0], factor, full, dist="NORM_B32", extent=vector_rows)
            T.simd.vsts(maximum[0], row_max, full, dist="NORM_B32", extent=vector_rows)
            total = T.simd.alloc_var("float32")
            total = T.simd.vdup(T.float32(0.0), "float32", full)
            for row in T.serial(valid):
                probability = T.simd.vexpdif(T.simd.vld(scores[row, 0]), row_max, full)
                total = T.simd.vadd(total, probability, full)
                if single_tile:
                    T.simd.vsts(
                        scores[row, 0], probability, full, dist="NORM_B32", extent=vector_rows
                    )
                else:
                    converted = T.simd.vcvt(
                        probability, dtype, full, round="ROUND_R", sat=False, part=0
                    )
                    packed = T.simd.vpack(T.reinterpret(converted, "uint32x64"), part=0)
                    probability_ptr = T.simd.vsstb(
                        T.reinterpret(packed, dtype + "x128"),
                        probability_ptr,
                        T.int32(((key_tile + 1) << 16) | 1),
                        probability_mask,
                        update=True,
                    )
            T.simd.vsts(block_sum[0], total, full, dist="NORM_B32", extent=vector_rows)
            T.simd.mem_bar("VST_VLD")
            if single_tile:
                inverse = T.simd.vdiv(
                    T.simd.vdup(T.float32(1.0), "float32", full), total, full, precision="ftz_true"
                )
                for row in T.serial(valid):
                    normalized = T.simd.vmul(T.simd.vld(scores[row, 0]), inverse, full)
                    converted = T.simd.vcvt(
                        normalized, dtype, full, round="ROUND_R", sat=False, part=0
                    )
                    packed = T.simd.vpack(T.reinterpret(converted, "uint32x64"), part=0)
                    probability_ptr = T.simd.vsstb(
                        T.reinterpret(packed, dtype + "x128"),
                        probability_ptr,
                        T.int32(((key_tile + 1) << 16) | 1),
                        probability_mask,
                        update=True,
                    )
            zero_bits = T.simd.vdup(T.uint32(0), "uint32")
            zero_probability = T.reinterpret(zero_bits, dtype + "x128")
            for row in T.serial(valid, key_tile):  # noqa: B007 - pointer-updating TIR loop
                probability_ptr = T.simd.vsstb(
                    zero_probability,
                    probability_ptr,
                    T.int32(((key_tile + 1) << 16) | 1),
                    probability_mask,
                    update=True,
                )

    @T.prim_func
    def nsa_compressed_long_serial(
        q: T.Tensor((tokens, heads, dim_k), dtype),
        k_cmp: T.Tensor((chunk_num, heads_kv, dim_k), dtype),
        v_cmp: T.Tensor((chunk_num, heads_kv, dim_v), dtype),
        offsets: T.Tensor((batch + 1,), "int32"),
        chunk_offsets: T.Tensor((batch + 1,), "int32"),
        token_indices: T.Tensor((tokens, 2), "int32"),
        output: T.Tensor((tokens, heads, dim_v), dtype),
        lse: T.Tensor((tokens, heads), dtype),
    ):
        with T.MixedKernel(grid, sids=2) as (bx, sid):
            q_l1 = T.alloc_l1((head_tile, dim_k), dtype)
            k_l1 = T.alloc_l1((key_tile, dim_k), dtype)
            v_l1 = T.alloc_l1((key_tile, dim_v), dtype)
            p_l1 = T.alloc_l1((key_tile, head_tile), dtype)
            q_l0 = T.alloc_l0b((head_tile, dim_k), dtype)
            k_l0 = T.alloc_l0a((key_tile, dim_k), dtype)
            p_l0 = T.alloc_l0a((head_tile, key_tile), dtype)
            v_l0 = T.alloc_l0b((dim_v, key_tile), dtype)
            scores_l0c = T.alloc_l0c((key_tile, head_tile), "float32")
            value_l0c = T.alloc_l0c((head_tile, dim_v), "float32")
            keys = T.alloc_shared((key_tile // 2, dim_k), dtype)
            values = T.alloc_shared((key_tile // 2, dim_v), dtype)
            scores = T.alloc_shared((key_tile, vector_rows), "float32")
            probabilities = T.alloc_shared((key_tile + 1, vector_rows), dtype)
            T.annotate_layout({probabilities: make_ascend_compact_nz_layout(probabilities)})
            value_tile = T.alloc_shared((vector_rows, dim_v), "float32")
            result = T.alloc_shared((vector_rows, dim_v), dtype)
            block_sum = T.alloc_shared((vector_rows,), "float32")
            # LSE consumes the eight row scalars in one vector load. Pad its
            # sources to a full register so that load stays within each buffer.
            maximum = T.alloc_shared((softmax_tile,), "float32")
            denominator = T.alloc_shared((softmax_tile,), "float32")
            numerator = T.alloc_shared((vector_rows, dim_v), "float32")
            alpha = T.alloc_shared((vector_rows,), "float32")
            lse_values = T.alloc_shared((vector_rows,), "float32")
            lse_tokens = T.reshape(lse_values, (token_tile // 2, 16))  # noqa: F841 - retain the validated TIR source
            result_tokens = T.reshape(result, (token_tile // 2, 16, dim_v))
            # A prepared QK tile and the preceding tile's PV operands coexist.
            # Keep the online softmax state outside that two-slot lifetime.
            T.annotate_buffer_versions(
                {
                    q_l1: 1,
                    k_l1: 1,
                    v_l1: 1,
                    p_l1: 1,
                    q_l0: 1,
                    k_l0: 1,
                    p_l0: 1,
                    v_l0: 1,
                    scores_l0c: 1,
                    value_l0c: 1,
                    keys: 1,
                    values: 1,
                    scores: 1,
                    probabilities: 1,
                    value_tile: 1,
                    result: 1,
                    block_sum: 1,
                    maximum: 1,
                    denominator: 1,
                    numerator: 1,
                    alpha: 1,
                    lse_values: 1,
                }
            )

            for request in T.serial(batch):
                request_begin = offsets[request]
                length = offsets[request + 1] - request_begin
                if length > block_size * key_tile:
                    levels = length // block_size + 1
                    tasks = levels * (block_size // token_tile) * token_tasks
                    for step in T.serial(T.ceildiv(tasks, grid)):
                        task = step * grid + bx
                        if task < tasks:
                            closed = task // ((block_size // token_tile) * token_tasks)
                            part = task // token_tasks % (block_size // token_tile)
                            kv_head = task % token_tasks // head_groups
                            head_group = task % head_groups
                            head_start = kv_head * (head_groups * 16) + head_group * 16
                            position = T.if_then_else(
                                closed == 0,
                                part * token_tile,
                                closed * block_size - 1 + part * token_tile,
                            )
                            active_end = T.if_then_else(
                                closed == 0, T.min(length, block_size - 1), length
                            )
                            token = request_begin + position
                            valid_tokens = T.max(0, T.min(token_tile, active_end - position))
                            chunk_begin = chunk_offsets[request]
                            if valid_tokens > 0:
                                if closed > 0:
                                    for qt in T.serial(token_tile):
                                        if qt < valid_tokens:
                                            T.copy(
                                                q[token + qt, head_start : head_start + 16, :],
                                                q_l1[qt * 16 : (qt + 1) * 16, :],
                                            )
                                    T.copy(q_l1, q_l0)
                                    for tile in T.serial(T.ceildiv(closed, key_tile)):
                                        start = tile * key_tile
                                        valid = T.min(key_tile, closed - start)
                                        # Offset the consumers by one iteration: QK for tile
                                        # i+1 can run while the AIVs normalize tile i for PV.
                                        # Both AIVs read contiguous rows. The tail is zeroed before
                                        # DMA so future summaries, including NaNs, are never read.
                                        load_start = T.cast(
                                            chunk_begin + start + sid * (key_tile // 2), "int32"
                                        )
                                        local_valid = T.max(
                                            0, T.min(key_tile // 2, valid - sid * (key_tile // 2))
                                        )
                                        if local_valid < key_tile // 2:
                                            with T.SimdVF():
                                                zero_bits = T.simd.vdup(T.uint32(0), "uint32")
                                                zero = T.reinterpret(zero_bits, dtype + "x128")
                                                key_mask = T.simd.pset(
                                                    16, "PAT_ALL" if dim_k == 128 else "PAT_VL64"
                                                )
                                                value_mask = T.simd.pset(
                                                    16, "PAT_ALL" if dim_v == 128 else "PAT_VL64"
                                                )
                                                for row in T.serial(local_valid, key_tile // 2):
                                                    T.simd.vsts(
                                                        keys[row, 0],
                                                        zero,
                                                        key_mask,
                                                        dist="NORM_B16",
                                                        extent=dim_k,
                                                    )
                                                    T.simd.vsts(
                                                        values[row, 0],
                                                        zero,
                                                        value_mask,
                                                        dist="NORM_B16",
                                                        extent=dim_v,
                                                    )
                                        if local_valid > 0:
                                            T.copy(
                                                k_cmp[
                                                    load_start : load_start + local_valid,
                                                    kv_head,
                                                    :,
                                                ],
                                                keys[:local_valid, :],
                                            )
                                            T.copy(
                                                v_cmp[
                                                    load_start : load_start + local_valid,
                                                    kv_head,
                                                    :,
                                                ],
                                                values[:local_valid, :],
                                            )
                                        T.dual_copy(keys, k_l1)
                                        T.dual_copy(values, v_l1)
                                        T.copy(k_l1, k_l0)
                                        # Transpose in the L1-to-L0 path, retaining coalesced GM reads.
                                        T.copy(v_l1, v_l0, transpose=True)
                                        T.gemm(
                                            k_l0,
                                            q_l0,
                                            scores_l0c,
                                            transpose_B=True,
                                            clear_accum=True,
                                        )
                                        T.dual_copy(scores_l0c, scores)
                                        softmax_simd(
                                            scores,
                                            maximum,
                                            alpha,
                                            block_sum,
                                            probabilities,
                                            valid,
                                            tile == 0,
                                            closed <= key_tile,
                                        )
                                        T.dual_copy(probabilities[:key_tile, :], p_l1)
                                        T.copy(p_l1, p_l0, transpose=True)
                                        T.gemm(
                                            p_l0,
                                            v_l0,
                                            value_l0c,
                                            transpose_B=True,
                                            clear_accum=True,
                                        )
                                        if closed <= key_tile:
                                            T.dual_copy(value_l0c, value_tile)
                                            with T.SimdVF():
                                                full = T.simd.pset(32, "PAT_ALL")
                                                T.simd.vsts(
                                                    denominator[0],
                                                    T.simd.vld(block_sum[0]),
                                                    full,
                                                    dist="NORM_B32",
                                                    extent=vector_rows,
                                                )
                                                for h in T.serial(vector_rows):
                                                    for c in T.serial(dim_v // 64):
                                                        converted = T.simd.vcvt(
                                                            T.simd.vld(value_tile[h, c * 64]),
                                                            dtype,
                                                            full,
                                                            round="ROUND_R",
                                                            sat=False,
                                                        )
                                                        T.simd.vsts(
                                                            result[h, c * 64],
                                                            converted,
                                                            full,
                                                            dist="PK_B32",
                                                            extent=64,
                                                        )
                                        else:
                                            T.dual_copy(value_l0c, value_tile)
                                            if tile == 0:
                                                with T.SimdVF():
                                                    mask = T.simd.pset(32, "PAT_ALL")
                                                    one = T.simd.pset(32, "PAT_VL1")
                                                    for h in T.serial(vector_rows):
                                                        total = T.simd.vld(block_sum[h], "BRC_B32")
                                                        T.simd.vsts(
                                                            denominator[h],
                                                            total,
                                                            one,
                                                            dist="ONEPT_B32",
                                                            extent=1,
                                                        )
                                                        for c in T.serial(dim_v // 64):
                                                            value = T.simd.vld(
                                                                value_tile[h, c * 64]
                                                            )
                                                            T.simd.vsts(
                                                                numerator[h, c * 64],
                                                                value,
                                                                mask,
                                                                dist="NORM_B32",
                                                                extent=64,
                                                            )
                                            else:
                                                with T.SimdVF():
                                                    mask = T.simd.pset(32, "PAT_ALL")
                                                    one = T.simd.pset(32, "PAT_VL1")
                                                    for h in T.serial(vector_rows):
                                                        factor = T.simd.vld(alpha[h], "BRC_B32")
                                                        total = T.simd.vadd(
                                                            T.simd.vmul(
                                                                T.simd.vld(
                                                                    denominator[h], "BRC_B32"
                                                                ),
                                                                factor,
                                                                mask,
                                                            ),
                                                            T.simd.vld(block_sum[h], "BRC_B32"),
                                                            mask,
                                                        )
                                                        T.simd.vsts(
                                                            denominator[h],
                                                            total,
                                                            one,
                                                            dist="ONEPT_B32",
                                                            extent=1,
                                                        )
                                                        for c in T.serial(dim_v // 64):
                                                            updated = T.simd.vadd(
                                                                T.simd.vmul(
                                                                    T.simd.vld(
                                                                        numerator[h, c * 64]
                                                                    ),
                                                                    factor,
                                                                    mask,
                                                                ),
                                                                T.simd.vld(value_tile[h, c * 64]),
                                                                mask,
                                                            )
                                                            T.simd.vsts(
                                                                numerator[h, c * 64],
                                                                updated,
                                                                mask,
                                                                dist="NORM_B32",
                                                                extent=64,
                                                            )

                                    if closed > key_tile:
                                        normalize_rows(numerator, denominator, result)
                                    with T.SimdVF():
                                        rows = T.simd.pset(32, "PAT_ALL")
                                        empty_lse = T.simd.vdup(T.float32(0.0), "float32", rows)
                                        one = T.simd.vdup(T.float32(1.0), "float32", rows)
                                        total = T.simd.vld(denominator[0])
                                        row_maximum = T.simd.vld(maximum[0])
                                        positive = T.simd.vcmps(
                                            total, T.float32(0.0), rows, op="gt"
                                        )
                                        safe_total = T.simd.vsel(total, one, positive)
                                        logarithm = T.simd.vln(
                                            safe_total, rows, precision="ftz_true"
                                        )
                                        logsumexp = T.simd.vadd(row_maximum, logarithm, rows)
                                        logsumexp = T.simd.vsel(logsumexp, empty_lse, positive)
                                        T.simd.vsts(
                                            lse_values[0],
                                            logsumexp,
                                            rows,
                                            dist="NORM_B32",
                                            extent=vector_rows,
                                        )
                                else:
                                    with T.SimdVF():
                                        full = T.simd.pset(
                                            16, "PAT_ALL" if dim_v == 128 else "PAT_VL64"
                                        )
                                        rows = T.simd.pset(32, "PAT_ALL")
                                        zero_bits = T.simd.vdup(T.uint32(0), "uint32")
                                        zero = T.reinterpret(zero_bits, dtype + "x128")
                                        for h in T.serial(vector_rows):
                                            T.simd.vsts(
                                                result[h, 0],
                                                zero,
                                                full,
                                                dist="NORM_B16",
                                                extent=dim_v,
                                            )
                                        empty_lse = T.simd.vdup(T.float32(0.0), "float32", rows)
                                        T.simd.vsts(
                                            lse_values[0],
                                            empty_lse,
                                            rows,
                                            dist="NORM_B32",
                                            extent=vector_rows,
                                        )
                                output_begin = token + sid * (token_tile // 2)
                                output_count = T.max(
                                    0,
                                    T.min(token_tile // 2, valid_tokens - sid * (token_tile // 2)),
                                )
                                if output_count > 0:
                                    with T.SimtVF(threads=64):
                                        for row in T.Parallel(vector_rows):
                                            local_token = row % (token_tile // 2)
                                            local_head = row // (token_tile // 2)
                                            if local_token < output_count:
                                                lse[
                                                    output_begin + local_token,
                                                    head_start + local_head,
                                                ] = T.cast(
                                                    lse_values[local_token * 16 + local_head], dtype
                                                )
                                    T.copy(
                                        result_tokens[:output_count, :, :],
                                        output[
                                            output_begin : output_begin + output_count,
                                            head_start : head_start + 16,
                                            :,
                                        ],
                                    )

    return nsa_compressed_long_serial


@functools.lru_cache(maxsize=64)
def _compile_nsa_compressed_varlen_kernel(
    heads: int,
    heads_kv: int,
    dim_k: int,
    dim_v: int,
    block_size: int,
    scale: float,
    dtype: str,
    num_blocks: int,
):
    """Cache fast, long, and two-request kernels per model profile."""
    parameters = (heads, heads_kv, dim_k, dim_v, block_size, scale, dtype, num_blocks)
    return (
        tilelang.compile(
            _make_nsa_compressed_varlen_fast_kernel(*parameters), target="ascend", out_idx=None
        ),
        tilelang.compile(
            _make_nsa_compressed_varlen_long_kernel(*parameters), target="ascend", out_idx=None
        ),
        tilelang.compile(
            _make_nsa_compressed_varlen_two_kernel(*parameters), target="ascend", out_idx=None
        ),
    )


class AscendNSACompressedFwdVarlenKernel(Kernel, NSACompressedFwdInterface):
    """Closed-chunk attention for the three compressed manifest workloads.

    The underlying builder keeps DK and DV independent for diagnostics. Public
    dispatch is restricted to the declared metadata shapes and parameters; the
    contents of offsets and chunk_offsets remain runtime inputs.
    """

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: NSACall) -> str | None:
        configuration = (
            call.batch,
            call.c_seq_len,
            call.chunk_num,
            call.heads,
            call.heads_kv,
            call.dim,
            call.dim_v,
            call.block_size,
            call.scale,
            call.dtype,
        )
        if configuration not in _CONFIGURATIONS:
            return "requires one of the three NSACompressedVarlenFwdOp manifest configurations"
        return super().refusal(call)

    def __init__(self, call: NSACall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype
        self._compiled = _compile_nsa_compressed_varlen_kernel(
            call.heads,
            call.heads_kv,
            call.dim,
            call.dim_v,
            call.block_size,
            call.scale,
            self.dtype_str,
            calibrated_cube_blocks(),
        )

    def forward(
        self,
        q: torch.Tensor,
        k_cmp: torch.Tensor,
        v_cmp: torch.Tensor,
        offsets: torch.Tensor,
        chunk_offsets: torch.Tensor,
        token_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        expected = (
            ("q", q, (self.call.c_seq_len, self.call.heads, self.call.dim), self.dtype),
            ("k_cmp", k_cmp, (self.call.chunk_num, self.call.heads_kv, self.call.dim), self.dtype),
            (
                "v_cmp",
                v_cmp,
                (self.call.chunk_num, self.call.heads_kv, self.call.dim_v),
                self.dtype,
            ),
            ("offsets", offsets, (self.call.batch + 1,), torch.int32),
            ("chunk_offsets", chunk_offsets, (self.call.batch + 1,), torch.int32),
            ("token_indices", token_indices, (self.call.c_seq_len, 2), torch.int32),
        )
        check_inputs(self, expected)
        # The manifest accepts strided inputs. Normalize reads without changing
        # the caller's tensors; vectorized payload loads also need aligned bases.
        normalized = tuple(tensor.contiguous() for _, tensor, _shape, _dtype in expected)
        normalized = tuple(
            vector_aligned(tensor) if i < 3 else tensor for i, tensor in enumerate(normalized)
        )
        tokens = q.shape[0]
        batch = offsets.shape[0] - 1
        output = torch.empty(
            (tokens, self.call.heads, self.call.dim_v), dtype=q.dtype, device=q.device
        )
        lse = torch.empty((tokens, self.call.heads), dtype=q.dtype, device=q.device)
        self._compiled[2 if batch == 2 else 0](*normalized, output, lse)
        if tokens > self.call.block_size * 32:
            self._compiled[1](*normalized, output, lse)
        return output, lse


register_kernel_type("NSACompressedVarlenFwdOp", "ascend", AscendNSACompressedFwdVarlenKernel)

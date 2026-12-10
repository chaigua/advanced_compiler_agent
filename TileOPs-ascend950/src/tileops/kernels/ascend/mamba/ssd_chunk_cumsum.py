"""Chunk-local FP32 scan with independent output storage conversion."""

import functools

import tilelang
import tilelang.ascend.language as T


@T.macro
def _preprocess(
    raw,
    input_tile,
    dma_input,
    first_head,
    stored,
    decay,
    bias_values,
    state,
    heads,
    width,
    count,
    first_part,
    save_state,
    dtype: str,
    bias: bool,
    softplus: bool,
    lower: float,
    upper: float,
):
    with T.SimdVF():
        mask = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        lanes = T.simd.vci(T.int32(0), "int32")
        offsets = T.reinterpret("uint32x64", T.simd.vmuls(lanes, T.int32(heads), mask))
        zero = T.simd.vdup(T.float32(0), "float32")
        indices = T.simd.alloc_local(6, "int32")
        for k in T.unroll(6, explicit=True):
            indices[k] = T.simd.vmaxs(
                T.simd.vadds(lanes, T.int32(-(1 << k)), mask), T.int32(0), mask
            )
        for r in T.serial(heads):
            if dma_input:
                av = T.simd.vld(decay[first_head + r], dist="BRC_B32")
                bv = T.simd.vld(bias_values[first_head + r], dist="BRC_B32")
            else:
                av = T.simd.vld(decay[r], dist="BRC_B32")
                bv = T.simd.vld(bias_values[r], dist="BRC_B32")
            carry = T.simd.alloc_local(1, "float32")
            carry[0] = zero
            if not first_part:
                carry[0] = T.simd.vld(state[r, 0], dist="BRC_B32")
            for part in T.serial(width // 64):
                if dma_input:
                    value = T.simd.vgather2(input_tile[part * 64, r], offsets, mask)
                else:
                    value = T.simd.vld(raw[r, part * 64])
                if bias:
                    value = T.simd.vadd(value, bv, mask)
                original = value
                if softplus:
                    e = T.simd.vexp(
                        T.simd.vmins(value, T.float32(20), mask),
                        mask,
                        precision="ftz_false",
                    )
                    normal = T.simd.vln(T.simd.vadds(e, T.float32(1), mask), mask)
                    poly = T.simd.vadds(
                        T.simd.vmuls(e, T.float32(-0.25), mask),
                        T.float32(1.0 / 3.0),
                        mask,
                    )
                    poly = T.simd.vadds(T.simd.vmul(e, poly, mask), T.float32(-0.5), mask)
                    poly = T.simd.vmul(
                        e,
                        T.simd.vadds(T.simd.vmul(e, poly, mask), T.float32(1), mask),
                        mask,
                    )
                    result = T.simd.vsel(
                        poly, normal, T.simd.vcmps(value, T.float32(-4), mask, op="lt")
                    )
                    value = T.simd.vsel(
                        value, result, T.simd.vcmps(value, T.float32(20), mask, op="gt")
                    )
                if not softplus or lower > 0:
                    value = T.simd.vmaxs(value, T.float32(lower), mask)
                if upper < float("inf"):
                    value = T.simd.vmins(value, T.float32(upper), mask)
                value = T.simd.vsel(original, value, T.simd.vcmp(original, original, mask, op="ne"))
                if dtype == "float32":
                    T.simd.vsts(stored[r, part * 64], value, mask, extent=64)
                else:
                    T.simd.vsts(
                        stored[r, part * 64],
                        T.simd.vcvt(value, dtype, sat=False),
                        mask,
                        dist="PK_B32",
                        extent=64,
                    )
                valid = T.simd.vcmps(lanes, count - part * 64, mask, op="lt")
                prefix = T.simd.alloc_local(1, "float32")
                prefix[0] = T.simd.vsel(T.simd.vmul(value, av, mask), zero, valid)
                for k in T.unroll(6, explicit=True):
                    shifted = T.simd.vselr(prefix[0], indices[k])
                    active = T.simd.vcmps(lanes, T.int32(1 << k), mask, op="ge")
                    prefix[0] = T.simd.vadd(prefix[0], shifted, active, mode="MODE_MERGING")
                scanned = T.simd.vadd(prefix[0], carry[0], mask)
                carry[0] = T.simd.vdupv(scanned, pos="POS_HIGHEST")
                T.simd.vsts(raw[r, part * 64], scanned, mask, extent=64)
            if save_state:
                T.simd.vsts(state[r, 0], carry[0], one, extent=1)
        T.simd.mem_bar("VST_VLD")


@T.macro
def _preprocess_packet(
    raw,
    input_tile,
    dma_input,
    first_head,
    stored,
    decay,
    bias_values,
    state,
    heads,
    scan_levels,
    width,
    count,
    first_part,
    save_state,
    dtype: str,
    bias: bool,
    softplus: bool,
    lower: float,
    upper: float,
):
    with T.SimdVF():
        mask = T.simd.pset(32)
        lanes = T.simd.vci(T.int32(0), "int32")
        head_lane = T.simd.vand(lanes, T.simd.vdup(T.int32(heads - 1), "int32"), mask)
        time_lane = T.simd.vshrs(lanes, T.int32(6 - scan_levels), mask)
        head_index = T.reinterpret("uint32x64", head_lane)
        av = T.simd.vgather2(decay[first_head], head_index, mask)
        bv = T.simd.vgather2(bias_values[first_head], head_index, mask)
        prefix_index = T.reinterpret(
            "uint32x64",
            T.simd.vadd(T.simd.vmuls(head_lane, T.int32(width + 8), mask), time_lane, mask),
        )
        store_index = T.reinterpret(
            "uint32x64",
            T.simd.vadd(T.simd.vmuls(head_lane, T.int32(width + 16), mask), time_lane, mask),
        )
        store_index16 = T.simd.vpack(store_index)
        last_index = T.reinterpret("uint32x64", T.simd.vadds(head_lane, T.int32(64 - heads), mask))
        zero = T.simd.vdup(T.float32(0), "float32")
        cp0 = T.simd.vdup(T.float32(-0.25), "float32")
        cp1 = T.simd.vdup(T.float32(1.0 / 3.0), "float32")
        cp2 = T.simd.vdup(T.float32(-0.5), "float32")
        cp3 = T.simd.vdup(T.float32(1.0), "float32")
        carry = T.simd.alloc_local(1, "float32")
        carry[0] = zero
        if not first_part:
            carry[0] = T.simd.vgather2(
                state[0, 0],
                T.reinterpret("uint32x64", T.simd.vmuls(head_lane, T.int32(8), mask)),
                mask,
            )
        indices = T.simd.alloc_local(scan_levels, "int32")
        for k in T.unroll(scan_levels, explicit=True):
            indices[k] = T.simd.vmaxs(
                T.simd.vadds(lanes, T.int32(-(heads << k)), mask), T.int32(0), mask
            )
        # Prepare independent packets before the serial prefix carry chain.
        values = T.simd.alloc_local(4, "float32")
        for packet in T.serial(width * heads // 256):
            for lane_packet in T.unroll(4, explicit=True):
                part = packet * 4 + lane_packet
                value = T.simd.vld(input_tile[part * (64 // heads), 0])
                if bias:
                    value = T.simd.vadd(value, bv, mask)
                original = value
                if softplus:
                    e = T.simd.vexp(value, mask, precision="ftz_false")
                    normal = T.simd.vln(T.simd.vadds(e, T.float32(1), mask), mask)
                    poly_reg = T.simd.alloc_local(1, "float32")
                    poly_reg[0] = cp0
                    T.simd.vmadd(poly_reg[0], e, cp1, mask)
                    T.simd.vmadd(poly_reg[0], e, cp2, mask)
                    T.simd.vmadd(poly_reg[0], e, cp3, mask)
                    poly = T.simd.vmul(e, poly_reg[0], mask)
                    result = T.simd.vsel(
                        poly, normal, T.simd.vcmps(value, T.float32(-4), mask, op="lt")
                    )
                    value = T.simd.vsel(
                        value, result, T.simd.vcmps(value, T.float32(20), mask, op="gt")
                    )
                if not softplus or lower > 0:
                    value = T.simd.vmaxs(value, T.float32(lower), mask)
                if upper < float("inf"):
                    value = T.simd.vmins(value, T.float32(upper), mask)
                if not softplus or lower > 0 or upper < float("inf"):
                    value = T.simd.vsel(
                        original, value, T.simd.vcmp(original, original, mask, op="ne")
                    )
                values[lane_packet] = value
            for lane_packet in T.unroll(4, explicit=True):
                part = packet * 4 + lane_packet
                value = values[lane_packet]
                valid = T.simd.vcmps(time_lane, count - part * (64 // heads), mask, op="lt")
                if dtype == "float32":
                    T.simd.vscatter(value, stored[0, part * (64 // heads)], store_index, mask)
                else:
                    narrow = T.simd.vcvt(value, dtype, sat=False)
                    packed = T.reinterpret(
                        dtype + "x128", T.simd.vpack(T.reinterpret("uint32x64", narrow))
                    )
                    narrow_mask = T.simd.pset(16, "PAT_VL64")
                    T.simd.vscatter(
                        packed,
                        stored[0, part * (64 // heads)],
                        store_index16,
                        narrow_mask,
                    )
                prefix = T.simd.alloc_local(1, "float32")
                if count == width:
                    prefix[0] = T.simd.vmul(value, av, mask)
                else:
                    prefix[0] = T.simd.vsel(T.simd.vmul(value, av, mask), zero, valid)
                for k in T.unroll(scan_levels, explicit=True):
                    shifted = T.simd.vselr(prefix[0], indices[k])
                    active = T.simd.vcmps(lanes, T.int32(heads << k), mask, op="ge")
                    prefix[0] = T.simd.vadd(prefix[0], shifted, active, mode="MODE_MERGING")
                scanned = T.simd.vadd(prefix[0], carry[0], mask)
                carry[0] = T.simd.vselr(scanned, last_index)
                T.simd.vscatter(scanned, raw[0, part * (64 // heads)], prefix_index, mask)
        if save_state:
            state_index = T.reinterpret("uint32x64", T.simd.vmuls(lanes, T.int32(8), mask))
            state_mask = T.simd.vcmps(lanes, T.int32(heads), mask, op="lt")
            T.simd.vscatter(carry[0], state[0, 0], state_index, state_mask)
        T.simd.mem_bar("VST_VLD")


@functools.lru_cache(maxsize=128)
def build_hybrid(b, s, h, q, dtype, bias, softplus, lower, upper):
    chunks = s // q
    head_tiles = (h + 31) // 32
    groups = b * head_tiles * chunks
    blocks = min(56, groups)

    @T.prim_func
    def main(
        DT: T.Tensor((b, s, h), "float32"),
        A: T.Tensor((h,), "float32"),
        Bias: T.Tensor((h,), "float32"),
        Out: T.Tensor((b, h, chunks, q), dtype),
        Prefix: T.Tensor((b, h, chunks, q), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            # Each SIMD packet covers two time steps for 32 heads (four for 16).
            input32 = T.alloc_shared((q, 32), "float32")
            input16 = T.alloc_shared((q, 16), "float32")
            product = T.alloc_shared((32, q + 8), "float32")
            stored = T.alloc_shared((32, q + 16), dtype)
            state = T.alloc_shared((32, 8), "float32")
            decay = T.alloc_shared((h,), "float32")
            bias_values = T.alloc_shared((h,), "float32")
            T.annotate_buffer_versions({input32: 2, input16: 2, product: 2, stored: 2})
            T.copy(A, decay)
            if bias:
                T.copy(Bias, bias_values)
            for step in T.Pipelined(T.ceildiv(groups, blocks), num_stages=2):
                group = step * blocks + bx
                if group < groups:
                    batch = group // (head_tiles * chunks)
                    first_head = group // chunks % head_tiles * 32
                    chunk = group % chunks
                    if first_head + 32 <= h:
                        T.copy(
                            DT[
                                batch,
                                chunk * q : (chunk + 1) * q,
                                first_head : first_head + 32,
                            ],
                            input32,
                        )
                        _preprocess_packet(
                            product,
                            input32,
                            True,
                            first_head,
                            stored,
                            decay,
                            bias_values,
                            state,
                            32,
                            1,
                            q,
                            q,
                            True,
                            False,
                            dtype,
                            bias,
                            softplus,
                            lower,
                            upper,
                        )
                        # Allow output allocation in L2; both outputs are written every call.
                        T.copy(
                            stored[:32, :q],
                            Out[batch, first_head : first_head + 32, chunk, :],
                            l2_cache_ctrl=0,
                        )
                        T.copy(
                            product[:32, :q],
                            Prefix[batch, first_head : first_head + 32, chunk, :],
                            l2_cache_ctrl=0,
                        )
                    else:
                        T.copy(
                            DT[
                                batch,
                                chunk * q : (chunk + 1) * q,
                                first_head : first_head + 16,
                            ],
                            input16,
                        )
                        _preprocess_packet(
                            product,
                            input16,
                            True,
                            first_head,
                            stored,
                            decay,
                            bias_values,
                            state,
                            16,
                            2,
                            q,
                            q,
                            True,
                            False,
                            dtype,
                            bias,
                            softplus,
                            lower,
                            upper,
                        )
                        T.copy(
                            stored[:16, :q],
                            Out[batch, first_head : first_head + 16, chunk, :],
                            l2_cache_ctrl=0,
                        )
                        T.copy(
                            product[:16, :q],
                            Prefix[batch, first_head : first_head + 16, chunk, :],
                            l2_cache_ctrl=0,
                        )

    return tilelang.compile(main, target="ascend", out_idx=[3, 4])


@functools.lru_cache(maxsize=128)
def build_balanced(b, s, h, q, dtype, bias, softplus, lower, upper):
    chunks = s // q
    # Balance work in 16-head units; each full tile costs two units.
    full_heads = h // 32
    full_groups = b * full_heads * chunks
    tail_groups = b * chunks
    blocks = min(56, full_groups + tail_groups)
    full_base, full_extra = divmod(full_groups, blocks)
    # Each core must also fit its indivisible share of full tiles.
    unit_capacity = max(
        (2 * full_groups + tail_groups + blocks - 1) // blocks,
        2 * ((full_groups + blocks - 1) // blocks),
    )

    @T.prim_func
    def main(
        DT: T.Tensor((b, s, h), "float32"),
        A: T.Tensor((h,), "float32"),
        Bias: T.Tensor((h,), "float32"),
        Out: T.Tensor((b, h, chunks, q), dtype),
        Prefix: T.Tensor((b, h, chunks, q), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            input32 = T.alloc_shared((q, 32), "float32")
            input16 = T.alloc_shared((q, 16), "float32")
            product = T.alloc_shared((32, q + 8), "float32")
            stored = T.alloc_shared((32, q + 16), dtype)
            state = T.alloc_shared((32, 8), "float32")
            decay = T.alloc_shared((h,), "float32")
            bias_values = T.alloc_shared((h,), "float32")
            T.annotate_buffer_versions({input32: 2, input16: 2, product: 2, stored: 2})
            T.copy(A, decay)
            if bias:
                T.copy(Bias, bias_values)
            full_count = full_base + T.if_then_else(bx < full_extra, 1, 0)
            tail_start = bx * (unit_capacity - 2 * full_base) - 2 * T.min(bx, full_extra)
            for step in T.Pipelined(unit_capacity - full_base, num_stages=2):
                if step < full_count:
                    tile = step * blocks + bx
                    batch = tile // (full_heads * chunks)
                    first_head = tile // chunks % full_heads * 32
                    chunk = tile % chunks
                    T.copy(
                        DT[
                            batch,
                            chunk * q : (chunk + 1) * q,
                            first_head : first_head + 32,
                        ],
                        input32,
                    )
                    _preprocess_packet(
                        product,
                        input32,
                        True,
                        first_head,
                        stored,
                        decay,
                        bias_values,
                        state,
                        32,
                        1,
                        q,
                        q,
                        True,
                        False,
                        dtype,
                        bias,
                        softplus,
                        lower,
                        upper,
                    )
                    T.copy(
                        stored[:32, :q],
                        Out[batch, first_head : first_head + 32, chunk, :],
                        l2_cache_ctrl=0,
                    )
                    T.copy(
                        product[:32, :q],
                        Prefix[batch, first_head : first_head + 32, chunk, :],
                        l2_cache_ctrl=0,
                    )
                else:
                    tile = tail_start + step - full_count
                    if step < unit_capacity - full_count and tile < tail_groups:
                        batch = tile // chunks
                        chunk = tile % chunks
                        first_head = full_heads * 32
                        T.copy(
                            DT[
                                batch,
                                chunk * q : (chunk + 1) * q,
                                first_head : first_head + 16,
                            ],
                            input16,
                        )
                        _preprocess_packet(
                            product,
                            input16,
                            True,
                            first_head,
                            stored,
                            decay,
                            bias_values,
                            state,
                            16,
                            2,
                            q,
                            q,
                            True,
                            False,
                            dtype,
                            bias,
                            softplus,
                            lower,
                            upper,
                        )
                        T.copy(
                            stored[:16, :q],
                            Out[batch, first_head : first_head + 16, chunk, :],
                            l2_cache_ctrl=0,
                        )
                        T.copy(
                            product[:16, :q],
                            Prefix[batch, first_head : first_head + 16, chunk, :],
                            l2_cache_ctrl=0,
                        )

    return tilelang.compile(main, target="ascend", out_idx=[3, 4])


@functools.lru_cache(maxsize=128)
def build(b, s, h, q, dtype, bias, softplus, lower, upper):
    if b * s * h >= 1048576 and h % 32 == 16 and 48 <= h <= 1024 and q <= 256 and q % 64 == 0:
        return build_balanced(b, s, h, q, dtype, bias, softplus, lower, upper)
    if b * s * h >= 1048576 and h % 16 == 0 and 32 <= h <= 1024 and q <= 256 and q % 64 == 0:
        return build_hybrid(b, s, h, q, dtype, bias, softplus, lower, upper)
    chunks = s // q
    heads = min(16, h)
    head_tiles = (h + heads - 1) // heads
    groups = b * head_tiles * chunks
    pitch = (q + 63) // 64 * 64
    width = min(1024, pitch)
    blocks = min(56, groups)
    dma_input = h % 8 == 0 and h % heads == 0
    cache_params = dma_input and h <= 1024

    @T.prim_func
    def main(
        DT: T.Tensor((b, s, h), "float32"),
        A: T.Tensor((h,), "float32"),
        Bias: T.Tensor((h,), "float32"),
        Out: T.Tensor((b, h, chunks, pitch), dtype),
        Prefix: T.Tensor((b, h, chunks, pitch), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            product = T.alloc_shared((heads, width + 8), "float32")
            input_tile = T.alloc_shared((width, heads), "float32")
            stored = T.alloc_shared((heads, width + 16), dtype)
            state = T.alloc_shared((heads, 8), "float32")
            decay = T.alloc_shared((max(8, h if cache_params else heads),), "float32")
            bias_values = T.alloc_shared((max(8, h if cache_params else heads),), "float32")
            if width <= 256:
                T.annotate_buffer_versions({input_tile: 2, product: 2, stored: 2})
            if cache_params:
                T.copy(A, decay[:h])
                if bias:
                    T.copy(Bias, bias_values[:h])
            for step in T.Pipelined(T.ceildiv(groups, blocks), num_stages=2 if width <= 256 else 1):
                group = step * blocks + bx
                if group < groups:
                    batch = group // (head_tiles * chunks)
                    first_head = group // chunks % head_tiles * heads
                    chunk = group % chunks
                    for part in T.serial(T.ceildiv(q, width)):
                        start = part * width
                        count = T.min(width, q - start)
                        physical = T.min(width, pitch - start)
                        if dma_input:
                            T.copy(
                                DT[
                                    batch,
                                    chunk * q + start : chunk * q + start + count,
                                    first_head : first_head + heads,
                                ],
                                input_tile[:count, :],
                            )
                        if not cache_params:
                            with T.SimtVF(threads=256):
                                for local_head in T.Parallel(heads):
                                    head = first_head + local_head
                                    av = T.alloc_var("float32")
                                    bv = T.alloc_var("float32")
                                    av = T.float32(0)
                                    bv = T.float32(0)
                                    if head < h:
                                        av = A[head]
                                        if bias:
                                            bv = Bias[head]
                                    decay[local_head] = av
                                    bias_values[local_head] = bv
                                if not dma_input:
                                    for j, local_head in T.Parallel(width, heads):
                                        head = first_head + local_head
                                        value = T.alloc_var("float32")
                                        value = T.float32(0)
                                        if head < h and j < count:
                                            if dma_input:
                                                value = input_tile[j, local_head]
                                            else:
                                                value = DT[batch, chunk * q + start + j, head]
                                        product[local_head, j] = value
                        if dma_input:
                            _preprocess_packet(
                                product,
                                input_tile,
                                dma_input,
                                first_head if cache_params else 0,
                                stored,
                                decay,
                                bias_values,
                                state,
                                heads,
                                (64 // heads).bit_length() - 1,
                                width,
                                count,
                                part == 0,
                                q > width,
                                dtype,
                                bias,
                                softplus,
                                lower,
                                upper,
                            )
                        else:
                            _preprocess(
                                product,
                                input_tile,
                                dma_input,
                                first_head if cache_params else 0,
                                stored,
                                decay,
                                bias_values,
                                state,
                                heads,
                                width,
                                count,
                                part == 0,
                                q > width,
                                dtype,
                                bias,
                                softplus,
                                lower,
                                upper,
                            )
                        if dma_input:
                            T.copy(
                                stored[:, :physical],
                                Out[
                                    batch,
                                    first_head : first_head + heads,
                                    chunk,
                                    start : start + physical,
                                ],
                                l2_cache_ctrl=0,
                            )
                            T.copy(
                                product[:, :physical],
                                Prefix[
                                    batch,
                                    first_head : first_head + heads,
                                    chunk,
                                    start : start + physical,
                                ],
                                l2_cache_ctrl=0,
                            )
                        else:
                            for local_head in T.serial(heads):
                                if first_head + local_head < h:
                                    T.copy(
                                        stored[local_head, :physical],
                                        Out[
                                            batch,
                                            first_head + local_head,
                                            chunk,
                                            start : start + physical,
                                        ],
                                        l2_cache_ctrl=0,
                                    )
                                    T.copy(
                                        product[local_head, :physical],
                                        Prefix[
                                            batch,
                                            first_head + local_head,
                                            chunk,
                                            start : start + physical,
                                        ],
                                        l2_cache_ctrl=0,
                                    )

    return tilelang.compile(main, target="ascend", out_idx=[3, 4])

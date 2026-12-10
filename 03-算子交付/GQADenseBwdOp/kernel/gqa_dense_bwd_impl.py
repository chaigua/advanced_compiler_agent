"""Ascend 950 dense GQA backward factories; adapted from TileOPs."""

import functools

import tilelang
import tilelang.ascend.language as T
from tilelang.layout import make_ascend_compact_nz_layout


@functools.lru_cache(maxsize=32)
def _row_stats(batch, length, heads, dim, scale, dtype):
    tile = 128
    chunks = (dim + 63) // 64
    total_rows = batch * length * heads
    tiles = (total_rows + tile - 1) // tile

    @T.prim_func
    def main(
        o: T.Tensor((total_rows, dim), dtype),
        do: T.Tensor((total_rows, dim), dtype),
        lse: T.Tensor((batch, heads, length), "float32"),
        delta: T.Tensor((batch, heads, length), "float32"),
        log2: T.Tensor((batch, heads, length), "float32"),
    ):
        with T.Kernel(tiles) as bx:
            first = bx * tile
            used = T.min(tile, total_rows - first)
            x = T.alloc_shared((tile, chunks * 64), dtype)
            dy = T.alloc_shared((tile, chunks * 64), dtype)
            d = T.alloc_shared((tile,), "float32")
            T.copy(o[first : first + used, :], x[:used, :dim])
            T.copy(do[first : first + used, :], dy[:used, :dim])
            with T.SimdVF():
                full = T.simd.pset(32)
                one = T.simd.pset(32, "PAT_VL1")
                for r in T.serial(used):
                    acc = T.simd.alloc_local((1,), "float32")
                    acc[0] = T.simd.vdup(T.float32(0), "float32", full)
                    for v in T.serial(chunks):
                        mask = T.simd.update_mask(T.min(64, dim - 64 * v), 32)
                        a = T.simd.vcvt(
                            T.simd.vld(x[r, v * 64], dist="UNPK_B16"), "float32", part=0
                        )
                        g = T.simd.vcvt(
                            T.simd.vld(dy[r, v * 64], dist="UNPK_B16"),
                            "float32",
                            part=0,
                        )
                        acc[0] = T.simd.vadd(acc[0], T.simd.vmul(a, g, mask), full)
                    total = T.simd.vmuls(T.simd.vcadd(acc[0], full), T.float32(scale), one)
                    T.simd.vsts(d[r], total, one, dist="ONEPT_B32")
            with T.SimtVF(threads=128):
                for r in T.Parallel(tile):
                    if r < used:
                        idx = first + r
                        b = idx // (length * heads)
                        h = idx % heads
                        pos = idx // heads % length
                        delta[b, h, pos] = d[r]
                        v = lse[b, h, pos]
                        log2[b, h, pos] = T.if_then_else(
                            v == -T.infinity("float32"),
                            T.infinity("float32"),
                            v * 1.4426950408889634,
                        )

    return tilelang.compile(main, target="ascend", out_idx=[3, 4])


@functools.lru_cache(maxsize=64)
def _backward(batch, length, heads, kv_heads, dim, dtype, causal, wl, wr, scale, cap, kv_owner):
    tile = 64
    tiles = (length + tile - 1) // tile
    sp = tiles * tile
    dp = (dim + 15) // 16 * 16
    group = heads // kv_heads
    owners = kv_heads if kv_owner else heads
    rows = tile // 2
    correct_dk = kv_owner and dtype == "bfloat16" and group > 1
    vector_softmax = cap == 0 and wl < 0 and wr < 0

    @T.prim_func
    def main(
        q: T.Tensor((batch, sp, heads, dp), dtype),
        k: T.Tensor((batch, sp, kv_heads, dp), dtype),
        v: T.Tensor((batch, sp, kv_heads, dp), dtype),
        do: T.Tensor((batch, sp, heads, dp), dtype),
        log2: T.Tensor((batch, heads, sp), "float32"),
        delta: T.Tensor((batch, heads, sp), "float32"),
        grad: T.Tensor((batch, sp, owners, dp), dtype),
        grad_v: T.Tensor((batch, sp, kv_heads, dp), dtype) if kv_owner else None,
    ):
        with T.MixedKernel(batch * owners * tiles) as (bx, sub):
            b = bx // (owners * tiles)
            owner = bx // tiles % owners
            own_tile = bx % tiles
            own = own_tile * tile
            left_qk = T.alloc_l1((tile, dp), dtype)
            right_qk = T.alloc_l1((tile, dp), dtype)
            left_dp = T.alloc_l1((tile, dp), dtype)
            right_dp = T.alloc_l1((tile, dp), dtype)
            ds_l1 = T.alloc_l1((tile, tile), dtype)
            p_l1 = T.alloc_l1((tile, tile), dtype)
            right_t = T.alloc_l1((dp, tile), dtype)
            score = T.alloc_l0c((tile, tile), "float32")
            dprob = T.alloc_l0c((tile, tile), "float32")
            accum = T.alloc_l0c((tile, dp), "float32")
            accum_v = T.alloc_l0c((tile, dp), "float32")
            su = T.alloc_shared((rows, tile), "float32")
            du = T.alloc_shared((rows, tile), "float32")
            prob = T.alloc_shared((rows, tile), dtype)
            deriv = T.alloc_shared((rows, tile), dtype)
            if correct_dk:
                ds_lo = T.alloc_shared((rows, tile), dtype)
            if vector_softmax:
                lu = T.alloc_shared((tile,), "float32")
                dl = T.alloc_shared((tile,), "float32")
                if not kv_owner:
                    T.copy(log2[b, owner, own : own + tile], lu)
                    T.copy(delta[b, owner, own : own + tile], dl)
            if kv_owner:
                T.copy(k[b, own : own + tile, owner, :], left_qk)
                T.copy(v[b, own : own + tile, owner, :], left_dp)
            else:
                T.copy(q[b, own : own + tile, owner, :], left_qk)
                T.copy(do[b, own : own + tile, owner, :], left_dp)
            begin = own_tile if kv_owner and causal else 0
            limit = own_tile + 1 if not kv_owner and causal else tiles
            for g in T.serial(group if kv_owner else 1):
                h = owner * group + g if kv_owner else owner
                kh = owner if kv_owner else owner // group
                for j in T.serial(begin, limit):
                    other = j * tile
                    if kv_owner:
                        T.copy(q[b, other : other + tile, h, :], right_qk)
                        T.copy(do[b, other : other + tile, h, :], right_dp)
                    else:
                        T.copy(k[b, other : other + tile, kh, :], right_qk)
                        T.copy(v[b, other : other + tile, kh, :], right_dp)
                    T.gemm(left_qk, right_qk, score, transpose_B=True, clear_accum=True)
                    T.dual_copy(score, su)
                    T.gemm(left_dp, right_dp, dprob, transpose_B=True, clear_accum=True)
                    T.dual_copy(dprob, du)
                    if vector_softmax:
                        if kv_owner:
                            T.copy(log2[b, h, other : other + tile], lu)
                            T.copy(delta[b, h, other : other + tile], dl)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            zero = T.simd.vdup(T.float32(0), "float32", full)
                            for rr in T.serial(rows):
                                pos = own + sub * rows + rr
                                if kv_owner:
                                    ls = T.simd.vld(lu[0])
                                    de = T.simd.vld(dl[0])
                                else:
                                    ls = T.simd.vld(lu[sub * rows + rr], dist="BRC_B32")
                                    de = T.simd.vld(dl[sub * rows + rr], dist="BRC_B32")
                                z = T.simd.vmuls(T.simd.vld(su[rr, 0]), T.float32(scale), full)
                                p = T.simd.vexpdif(
                                    z,
                                    T.simd.vmuls(ls, T.float32(0.6931471805599453), full),
                                    full,
                                )
                                valid_count = T.min(tile, length - other)
                                if causal and not kv_owner:
                                    valid_count = T.min(valid_count, pos - other + 1)
                                mask = T.simd.update_mask(
                                    T.if_then_else(pos < length, T.max(0, valid_count), 0), 32
                                )
                                p = T.simd.vsel(p, zero, mask)
                                if causal and kv_owner:
                                    excluded = T.simd.update_mask(
                                        T.max(0, T.min(tile, pos - other)), 32
                                    )
                                    p = T.simd.vsel(zero, p, excluded)
                                dscore = T.simd.vmul(
                                    p,
                                    T.simd.vsub(
                                        T.simd.vmuls(
                                            T.simd.vld(du[rr, 0]),
                                            T.float32(scale),
                                            full,
                                        ),
                                        de,
                                        full,
                                    ),
                                    full,
                                )
                                rounded = T.simd.vcvt(
                                    dscore, dtype, round="ROUND_R", sat=False, part=0
                                )
                                T.simd.vsts(deriv[rr, 0], rounded, full, dist="PK_B32")
                                if correct_dk:
                                    err = T.simd.vsub(
                                        dscore, T.simd.vcvt(rounded, "float32", part=0), full
                                    )
                                    T.simd.vsts(
                                        ds_lo[rr, 0],
                                        T.simd.vcvt(err, dtype, round="ROUND_R", sat=False, part=0),
                                        full,
                                        dist="PK_B32",
                                    )
                                if kv_owner:
                                    T.simd.vsts(
                                        prob[rr, 0],
                                        T.simd.vcvt(p, dtype, round="ROUND_R", sat=False, part=0),
                                        full,
                                        dist="PK_B32",
                                    )
                    else:
                        with T.SimtVF(threads=128):
                            for rr, c in T.Parallel(rows, tile):
                                qi = other + c if kv_owner else own + sub * rows + rr
                                ki = own + sub * rows + rr if kv_owner else other + c
                                visible = qi < length and ki < length
                                if causal:
                                    visible = visible and ki <= qi
                                if wl >= 0:
                                    visible = visible and ki >= qi - wl
                                if wr >= 0:
                                    visible = visible and ki <= qi + wr
                                prob[rr, c] = 0
                                deriv[rr, c] = 0
                                if correct_dk:
                                    ds_lo[rr, c] = 0
                                if visible:
                                    z = su[rr, c] * scale
                                    dz = T.alloc_local((1,), "float32")
                                    dz[0] = du[rr, c] * scale - delta[b, h, qi]
                                    if cap > 0:
                                        clipped = T.tanh(z / cap)
                                        z = cap * clipped
                                        dz[0] *= 1 - clipped * clipped
                                    p = T.exp2(z * 1.4426950408889634 - log2[b, h, qi])
                                    if kv_owner:
                                        prob[rr, c] = p
                                    raw = p * dz[0]
                                    rounded = T.cast(raw, dtype)
                                    deriv[rr, c] = rounded
                                    if correct_dk:
                                        ds_lo[rr, c] = T.cast(
                                            raw - T.cast(rounded, "float32"), dtype
                                        )
                    T.dual_copy(deriv, ds_l1)
                    if kv_owner:
                        T.copy(q[b, other : other + tile, h, :], right_t, transpose=True)
                    else:
                        T.copy(k[b, other : other + tile, kh, :], right_t, transpose=True)
                    T.gemm(
                        ds_l1,
                        right_t,
                        accum,
                        transpose_B=True,
                        clear_accum=(g == 0 and j == begin),
                    )
                    if correct_dk:
                        # BF16 rounds dS before the Q contraction. Recover the low
                        # term in FP32 dK when multiple query heads contribute.
                        T.dual_copy(ds_lo, ds_l1)
                        T.gemm(ds_l1, right_t, accum, transpose_B=True, clear_accum=False)
                    if kv_owner:
                        T.dual_copy(prob, p_l1)
                        T.copy(do[b, other : other + tile, h, :], right_t, transpose=True)
                        T.gemm(
                            p_l1,
                            right_t,
                            accum_v,
                            transpose_B=True,
                            clear_accum=(g == 0 and j == begin),
                        )
            T.copy(accum, grad[b, own : own + tile, owner, :])
            if kv_owner:
                T.copy(accum_v, grad_v[b, own : own + tile, owner, :])

    return tilelang.compile(main, target="ascend", out_idx=[6, 7] if kv_owner else [6])


@functools.lru_cache(maxsize=64)
def _backward_regular(
    batch, length, heads, kv_heads, dim, dtype, causal, wl, wr, scale, cap, kv_owner, fused=False
):
    assert kv_owner and fused, "This C75 builder is a fused KV-owned specialization"
    assert cap == 0 and wl < 0 and (wr < 0), "Window and softcap use the general kernel"
    assert dim == 128 and length % 128 == 0
    tile = 128
    tiles = (length + tile - 1) // tile
    sp = tiles * tile
    dp = (dim + 15) // 16 * 16
    group = heads // kv_heads
    owners = kv_heads
    rows = tile // 2
    correct_dk = dtype == "bfloat16" and group > 1
    dq_dtype = dtype

    @T.prim_func
    def main(
        q: T.Tensor((batch, sp, heads, dp), dtype),
        k: T.Tensor((batch, sp, kv_heads, dp), dtype),
        v: T.Tensor((batch, sp, kv_heads, dp), dtype),
        do: T.Tensor((batch, sp, heads, dp), dtype),
        log2: T.Tensor((batch, heads, sp), "float32"),
        o: T.Tensor((batch, sp, heads, dp), dtype),
        grad: T.Tensor((batch, sp, owners, dp), dtype),
        grad_v: T.Tensor((batch, sp, kv_heads, dp), dtype),
        dq_sum: T.Tensor((batch, sp, heads, dp), dq_dtype),
    ):
        with T.MixedKernel(batch * owners * tiles) as (bx, sub):
            b = bx // owners % batch
            owner = bx % owners
            own_tile = bx // (batch * owners)
            own = own_tile * tile
            left_qk = T.alloc_l1((tile, dp), dtype)
            right_qk = T.alloc_l1((tile, dp), dtype)
            left_dp = T.alloc_l1((tile, dp), dtype)
            right_dp = T.alloc_l1((tile, dp), dtype)
            ds_l1 = T.alloc_l1((tile, tile), dtype)
            p_l1 = T.alloc_l1((tile, tile), dtype)
            if correct_dk:
                ds_low_l1 = T.alloc_l1((tile, tile), dtype)
            grad_a = T.alloc_l0a((tile, tile), dtype)
            grad_b = T.alloc_l0b((dp, tile), dtype)
            score = T.alloc_l0c((tile, tile), "float32")
            dprob = T.alloc_l0c((tile, tile), "float32")
            accum = T.alloc_l0c((tile, dp), "float32")
            accum_v = T.alloc_l0c((tile, dp), "float32")
            su = T.alloc_shared((rows, tile), "float32")
            du = T.alloc_shared((rows, tile), "float32")
            prob = T.alloc_shared((rows + 1, tile), dtype)
            deriv = T.alloc_shared((rows + 1, tile), dtype)
            if correct_dk:
                ds_lo = T.alloc_shared((rows + 1, tile), dtype)
            T.annotate_layout(
                {
                    prob: make_ascend_compact_nz_layout(prob),
                    deriv: make_ascend_compact_nz_layout(deriv),
                }
            )
            if correct_dk:
                T.annotate_layout({ds_lo: make_ascend_compact_nz_layout(ds_lo)})
            ou = T.alloc_shared((tile, dp), dtype)
            dou = T.alloc_shared((tile, dp), dtype)
            lu = T.alloc_shared((tile,), "float32")
            dl = T.alloc_shared((tile,), "float32")
            T.copy(k[b, own : own + tile, owner, :], left_qk)
            T.copy(v[b, own : own + tile, owner, :], left_dp)
            T.annotate_buffer_versions(
                {
                    right_qk: 4,
                    right_dp: 4,
                    ds_l1: 2,
                    p_l1: 2,
                    grad_a: 2,
                    grad_b: 2,
                    su: 2,
                    du: 2,
                    prob: 1,
                    deriv: 1,
                    ou: 1,
                    dou: 1,
                    lu: 2,
                    dl: 2,
                    dprob: (1, "auto"),
                    accum: 1,
                    accum_v: 1,
                }
            )
            if correct_dk:
                T.annotate_buffer_versions({ds_low_l1: 2, ds_lo: 1})
            T.set_atomic("add", dq_dtype)
            begin = own_tile if causal else 0
            limit = tiles
            useful_iterations = group * (limit - begin)
            for it in T.Pipelined(
                T.max(3, useful_iterations) if group < 3 else useful_iterations,
                num_stages=4,
                annotations={"enable_offset": True},
            ):
                effective_it = T.min(it, useful_iterations - 1) if group < 3 else it
                g = effective_it // (limit - begin)
                j = begin + effective_it % (limit - begin)
                h = owner * group + g
                other = j * tile
                with T.Stage(0):
                    T.copy(q[b, other : other + tile, h, :], right_qk)
                    T.copy(do[b, other : other + tile, h, :], right_dp)
                    for _ in T.serial(1):
                        T.copy(left_qk, grad_a)
                        T.copy(right_qk, grad_b)
                        T.gemm(
                            grad_a,
                            grad_b,
                            score,
                            transpose_B=True,
                            clear_accum=True,
                            unit_flag_ctrl=3,
                        )
                        T.dual_copy(score, su, unit_flag_ctrl=3)
                    for _ in T.serial(1):
                        T.copy(left_dp, grad_a)
                        T.copy(right_dp, grad_b)
                        T.gemm(
                            grad_a,
                            grad_b,
                            dprob,
                            transpose_B=True,
                            clear_accum=True,
                            unit_flag_ctrl=3,
                        )
                        T.dual_copy(dprob, du, unit_flag_ctrl=3)
                    T.copy(log2[b, h, other : other + tile], lu)
                    T.copy(o[b, other : other + tile, h, :], ou)
                    T.copy(do[b, other : other + tile, h, :], dou)
                    with T.SimdVF():
                        full_delta = T.simd.pset(32)
                        one_delta = T.simd.pset(32, "PAT_VL1")
                        for dr in T.serial(tile):
                            oa = T.simd.vcvt(
                                T.simd.vld(ou[dr, 0], dist="UNPK_B16"), "float32", part=0
                            )
                            ob = T.simd.vcvt(
                                T.simd.vld(ou[dr, 64], dist="UNPK_B16"), "float32", part=0
                            )
                            da = T.simd.vcvt(
                                T.simd.vld(dou[dr, 0], dist="UNPK_B16"), "float32", part=0
                            )
                            db = T.simd.vcvt(
                                T.simd.vld(dou[dr, 64], dist="UNPK_B16"), "float32", part=0
                            )
                            product = T.simd.vadd(
                                T.simd.vmul(oa, da, full_delta),
                                T.simd.vmul(ob, db, full_delta),
                                full_delta,
                            )
                            total = T.simd.vmuls(
                                T.simd.vcadd(product, full_delta), T.float32(scale), one_delta
                            )
                            T.simd.vsts(dl[dr], total, one_delta, dist="ONEPT_B32")
                    with T.SimdVF():
                        full = T.simd.pset(32, "PAT_ALL")
                        b16 = T.simd.pset(16, "PAT_VL128")
                        zero = T.simd.vdup(T.float32(0), "float32", full)
                        p_ptr = T.simd.make_ubuf_ptr(
                            T.access_ptr(prob[0, 0], "w", rows + 1, tile), dtype
                        )
                        ds_ptr = T.simd.make_ubuf_ptr(
                            T.access_ptr(deriv[0, 0], "w", rows + 1, tile), dtype
                        )
                        if correct_dk:
                            low_ptr = T.simd.make_ubuf_ptr(
                                T.access_ptr(ds_lo[0, 0], "w", rows + 1, tile), dtype
                            )
                        le, lo = T.simd.vld2(lu[0], "DINTLV_B32")
                        inf = T.simd.vdup(T.infinity("float32"), "float32", full)
                        le = T.simd.vsel(
                            inf, le, T.simd.vcmps(le, -T.infinity("float32"), full, op="eq")
                        )
                        lo = T.simd.vsel(
                            inf, lo, T.simd.vcmps(lo, -T.infinity("float32"), full, op="eq")
                        )
                        de, do = T.simd.vld2(dl[0], "DINTLV_B32")
                        for rr in T.serial(rows):
                            se, so = T.simd.vld2(su[rr, 0], "DINTLV_B32")
                            dpe, dpo = T.simd.vld2(du[rr, 0], "DINTLV_B32")
                            pe = T.simd.vexpdif(T.simd.vmuls(se, T.float32(scale), full), le, full)
                            po = T.simd.vexpdif(T.simd.vmuls(so, T.float32(scale), full), lo, full)
                            if causal:
                                pos = own + sub * rows + rr
                                me = T.simd.update_mask(
                                    T.max(0, T.min(64, (pos - other + 1) // 2)), 32
                                )
                                mo = T.simd.update_mask(T.max(0, T.min(64, (pos - other) // 2)), 32)
                                pe = T.simd.vsel(zero, pe, me)
                                po = T.simd.vsel(zero, po, mo)
                            if group < 3:
                                active = T.simd.update_mask(
                                    T.if_then_else(it < useful_iterations, 64, 0), 32
                                )
                                pe = T.simd.vsel(pe, zero, active)
                                po = T.simd.vsel(po, zero, active)
                            dse = T.simd.vmul(
                                pe,
                                T.simd.vsub(T.simd.vmuls(dpe, T.float32(scale), full), de, full),
                                full,
                            )
                            dso = T.simd.vmul(
                                po,
                                T.simd.vsub(T.simd.vmuls(dpo, T.float32(scale), full), do, full),
                                full,
                            )
                            pe16 = T.simd.vcvt(pe, dtype, full, round="ROUND_R", sat=False, part=0)
                            po16 = T.simd.vcvt(po, dtype, full, round="ROUND_R", sat=False, part=1)
                            pmerged = T.simd.vor(
                                T.reinterpret(pe16, "uint16x128"),
                                T.reinterpret(po16, "uint16x128"),
                                b16,
                            )
                            p_ptr = T.simd.vsstb(
                                T.reinterpret(pmerged, dtype + "x128"),
                                p_ptr,
                                T.int32(rows + 1 << 16 | 1),
                                b16,
                                update=True,
                            )
                            dse16 = T.simd.vcvt(
                                dse, dtype, full, round="ROUND_R", sat=False, part=0
                            )
                            dso16 = T.simd.vcvt(
                                dso, dtype, full, round="ROUND_R", sat=False, part=1
                            )
                            dsmerged = T.simd.vor(
                                T.reinterpret(dse16, "uint16x128"),
                                T.reinterpret(dso16, "uint16x128"),
                                b16,
                            )
                            ds_ptr = T.simd.vsstb(
                                T.reinterpret(dsmerged, dtype + "x128"),
                                ds_ptr,
                                T.int32(rows + 1 << 16 | 1),
                                b16,
                                update=True,
                            )
                            if correct_dk:
                                lowe = T.simd.vsub(dse, T.simd.vcvt(dse16, "float32", part=0), full)
                                lowo = T.simd.vsub(dso, T.simd.vcvt(dso16, "float32", part=1), full)
                                lowe16 = T.simd.vcvt(
                                    lowe, dtype, full, round="ROUND_R", sat=False, part=0
                                )
                                lowo16 = T.simd.vcvt(
                                    lowo, dtype, full, round="ROUND_R", sat=False, part=1
                                )
                                lowmerged = T.simd.vor(
                                    T.reinterpret(lowe16, "uint16x128"),
                                    T.reinterpret(lowo16, "uint16x128"),
                                    b16,
                                )
                                low_ptr = T.simd.vsstb(
                                    T.reinterpret(lowmerged, dtype + "x128"),
                                    low_ptr,
                                    T.int32(rows + 1 << 16 | 1),
                                    b16,
                                    update=True,
                                )
                    T.dual_copy(deriv[:rows, :tile], ds_l1)
                    T.dual_copy(prob[:rows, :tile], p_l1)
                    if correct_dk:
                        T.dual_copy(ds_lo[:rows, :tile], ds_low_l1)
                with T.Stage(1):
                    for _ in T.serial(1):
                        T.copy(p_l1, grad_a)
                        T.copy(right_dp, grad_b, transpose=True)
                        T.gemm(grad_a, grad_b, accum_v, transpose_B=True, clear_accum=it == 0)
                    for _ in T.serial(1):
                        T.copy(ds_l1, grad_a)
                        T.copy(right_qk, grad_b, transpose=True)
                        T.gemm(grad_a, grad_b, accum, transpose_B=True, clear_accum=it == 0)
                    if correct_dk and (not causal or own_tile == 0):
                        for _ in T.serial(1):
                            T.copy(ds_low_l1, grad_a)
                            T.copy(right_qk, grad_b, transpose=True)
                            T.gemm(grad_a, grad_b, accum, transpose_B=True, clear_accum=False)
                    for _ in T.serial(1):
                        T.copy(ds_l1, grad_a, transpose=True)
                        T.copy(left_qk, grad_b, transpose=True)
                        T.gemm(
                            grad_a,
                            grad_b,
                            dprob,
                            transpose_B=True,
                            clear_accum=True,
                            unit_flag_ctrl=3,
                        )
                        T.copy(dprob, dq_sum[b, other : other + tile, h, :], unit_flag_ctrl=3)
            T.set_atomic_none()
            T.copy(accum, grad[b, own : own + tile, owner, :])
            T.copy(accum_v, grad_v[b, own : own + tile, owner, :])

    return tilelang.compile(main, target="ascend", out_idx=[6, 7])


@functools.lru_cache(maxsize=64)
def _backward_staged(
    batch, length, heads, kv_heads, dim, dtype, causal, wl, wr, scale, cap, kv_owner, fused=False
):
    assert kv_owner and fused, "This C75 builder is a fused KV-owned specialization"
    assert cap == 0 and wl < 0 and (wr < 0), "Window and softcap use the general kernel"
    assert dim == 128 and length % 128 == 0
    tile = 128
    tiles = (length + tile - 1) // tile
    sp = tiles * tile
    dp = (dim + 15) // 16 * 16
    group = heads // kv_heads
    owners = kv_heads
    rows = tile // 2
    correct_dk = dtype == "bfloat16" and group > 1
    dq_dtype = dtype
    logical_blocks = batch * owners * tiles
    cores = min(28, logical_blocks)
    loads = [0] * cores
    assignments = [[] for _ in range(cores)]
    for logical in range(logical_blocks):
        key_tile = logical // (batch * owners)
        core_id = min(range(cores), key=lambda c: (loads[c], len(assignments[c]), c))
        assignments[core_id].append(logical)
        loads[core_id] += group * (tiles - key_tile if causal else tiles)
    rounds = max(map(len, assignments))
    schedule = tuple(
        (
            assignments[c][w] if w < len(assignments[c]) else -1
            for w in range(rounds)
            for c in range(cores)
        )
    )

    def emit_lookup(first, end, indent):
        if end - first == 1:
            return " " * indent + "return " + str(schedule[first]) + ";\n"
        middle = (first + end) // 2
        return (
            " " * indent
            + "if (slot < "
            + str(middle)
            + ") {\n"
            + emit_lookup(first, middle, indent + 2)
            + " " * indent
            + "} else {\n"
            + emit_lookup(middle, end, indent + 2)
            + " " * indent
            + "}\n"
        )

    schedule_source = (
        "__aicore__ inline int gqa_work_id(int slot) {\n" + emit_lookup(0, len(schedule), 2) + "}\n"
    )

    @T.prim_func
    def main(
        q: T.Tensor((batch, sp, heads, dp), dtype),
        k: T.Tensor((batch, sp, kv_heads, dp), dtype),
        v: T.Tensor((batch, sp, kv_heads, dp), dtype),
        do: T.Tensor((batch, sp, heads, dp), dtype),
        log2: T.Tensor((batch, heads, sp), "float32"),
        o: T.Tensor((batch, sp, heads, dp), dtype),
        grad: T.Tensor((batch, sp, owners, dp), dtype),
        grad_v: T.Tensor((batch, sp, kv_heads, dp), dtype),
        dq_sum: T.Tensor((batch, sp, heads, dp), dq_dtype),
    ):
        with T.MixedKernel(cores) as (core, sub):
            T.import_source(schedule_source)
            for wave in T.serial(rounds):
                bx = T.call_extern("int32", "gqa_work_id", core + wave * cores)
                if bx >= 0:
                    b = bx // owners % batch
                    owner = bx % owners
                    own_tile = bx // (batch * owners)
                    own = own_tile * tile
                    left_qk = T.alloc_l1((tile, dp), dtype)
                    right_qk = T.alloc_l1((tile, dp), dtype)
                    left_dp = T.alloc_l1((tile, dp), dtype)
                    right_dp = T.alloc_l1((tile, dp), dtype)
                    ds_l1 = T.alloc_l1((tile, tile), dtype)
                    p_l1 = T.alloc_l1((tile, tile), dtype)
                    if correct_dk:
                        ds_low_l1 = T.alloc_l1((tile, tile), dtype)
                    grad_a = T.alloc_l0a((tile, tile), dtype)
                    grad_b = T.alloc_l0b((dp, tile), dtype)
                    score = T.alloc_l0c((tile, tile), "float32")
                    dprob = T.alloc_l0c((tile, tile), "float32")
                    accum = T.alloc_l0c((tile, dp), "float32")
                    accum_v = T.alloc_l0c((tile, dp), "float32")
                    su = T.alloc_shared((rows, tile), "float32")
                    du = T.alloc_shared((rows, tile), "float32")
                    prob = T.alloc_shared((rows + 1, tile), dtype)
                    deriv = T.alloc_shared((rows + 1, tile), dtype)
                    if correct_dk:
                        ds_lo = T.alloc_shared((rows + 1, tile), dtype)
                    T.annotate_layout(
                        {
                            prob: make_ascend_compact_nz_layout(prob),
                            deriv: make_ascend_compact_nz_layout(deriv),
                        }
                    )
                    if correct_dk:
                        T.annotate_layout({ds_lo: make_ascend_compact_nz_layout(ds_lo)})
                    ou = T.alloc_shared((tile, dp), dtype)
                    dou = T.alloc_shared((tile, dp), dtype)
                    lu = T.alloc_shared((tile,), "float32")
                    dl = T.alloc_shared((tile,), "float32")
                    T.copy(k[b, own : own + tile, owner, :], left_qk)
                    T.copy(v[b, own : own + tile, owner, :], left_dp)
                    T.annotate_buffer_versions(
                        {
                            right_qk: 4,
                            right_dp: 4,
                            ds_l1: 2,
                            p_l1: 2,
                            grad_a: 2,
                            grad_b: 2,
                            su: 2,
                            du: 2,
                            prob: 1,
                            deriv: 1,
                            ou: 1,
                            dou: 1,
                            lu: 2,
                            dl: 2,
                            dprob: (1, "auto"),
                            accum: 1,
                            accum_v: 1,
                        }
                    )
                    if correct_dk:
                        T.annotate_buffer_versions({ds_low_l1: 2, ds_lo: 1})
                    T.set_atomic("add", dq_dtype)
                    begin = own_tile if causal else 0
                    limit = tiles
                    useful_iterations = group * (limit - begin)
                    for it in T.Pipelined(
                        T.max(3, useful_iterations) if group < 3 else useful_iterations,
                        num_stages=4,
                        annotations={"enable_offset": True},
                    ):
                        effective_it = T.min(it, useful_iterations - 1) if group < 3 else it
                        g = effective_it // (limit - begin)
                        j = begin + effective_it % (limit - begin)
                        h = owner * group + g
                        other = j * tile
                        with T.Stage(0):
                            T.copy(q[b, other : other + tile, h, :], right_qk)
                            T.copy(do[b, other : other + tile, h, :], right_dp)
                            for _ in T.serial(1):
                                T.copy(left_qk, grad_a)
                                T.copy(right_qk, grad_b)
                                T.gemm(
                                    grad_a,
                                    grad_b,
                                    score,
                                    transpose_B=True,
                                    clear_accum=True,
                                    unit_flag_ctrl=3,
                                )
                                T.dual_copy(score, su, unit_flag_ctrl=3)
                            for _ in T.serial(1):
                                T.copy(left_dp, grad_a)
                                T.copy(right_dp, grad_b)
                                T.gemm(
                                    grad_a,
                                    grad_b,
                                    dprob,
                                    transpose_B=True,
                                    clear_accum=True,
                                    unit_flag_ctrl=3,
                                )
                                T.dual_copy(dprob, du, unit_flag_ctrl=3)
                            T.copy(log2[b, h, other : other + tile], lu)
                            T.copy(o[b, other : other + tile, h, :], ou)
                            T.copy(do[b, other : other + tile, h, :], dou)
                            with T.SimdVF():
                                full_delta = T.simd.pset(32)
                                one_delta = T.simd.pset(32, "PAT_VL1")
                                for dr in T.serial(tile):
                                    oa = T.simd.vcvt(
                                        T.simd.vld(ou[dr, 0], dist="UNPK_B16"), "float32", part=0
                                    )
                                    ob = T.simd.vcvt(
                                        T.simd.vld(ou[dr, 64], dist="UNPK_B16"), "float32", part=0
                                    )
                                    da = T.simd.vcvt(
                                        T.simd.vld(dou[dr, 0], dist="UNPK_B16"), "float32", part=0
                                    )
                                    db = T.simd.vcvt(
                                        T.simd.vld(dou[dr, 64], dist="UNPK_B16"), "float32", part=0
                                    )
                                    product = T.simd.vadd(
                                        T.simd.vmul(oa, da, full_delta),
                                        T.simd.vmul(ob, db, full_delta),
                                        full_delta,
                                    )
                                    total = T.simd.vmuls(
                                        T.simd.vcadd(product, full_delta),
                                        T.float32(scale),
                                        one_delta,
                                    )
                                    T.simd.vsts(dl[dr], total, one_delta, dist="ONEPT_B32")
                            with T.SimdVF():
                                full = T.simd.pset(32, "PAT_ALL")
                                b16 = T.simd.pset(16, "PAT_VL128")
                                zero = T.simd.vdup(T.float32(0), "float32", full)
                                p_ptr = T.simd.make_ubuf_ptr(
                                    T.access_ptr(prob[0, 0], "w", rows + 1, tile), dtype
                                )
                                ds_ptr = T.simd.make_ubuf_ptr(
                                    T.access_ptr(deriv[0, 0], "w", rows + 1, tile), dtype
                                )
                                if correct_dk:
                                    low_ptr = T.simd.make_ubuf_ptr(
                                        T.access_ptr(ds_lo[0, 0], "w", rows + 1, tile), dtype
                                    )
                                le, lo = T.simd.vld2(lu[0], "DINTLV_B32")
                                inf = T.simd.vdup(T.infinity("float32"), "float32", full)
                                le = T.simd.vsel(
                                    inf, le, T.simd.vcmps(le, -T.infinity("float32"), full, op="eq")
                                )
                                lo = T.simd.vsel(
                                    inf, lo, T.simd.vcmps(lo, -T.infinity("float32"), full, op="eq")
                                )
                                de, do = T.simd.vld2(dl[0], "DINTLV_B32")
                                for rr in T.serial(rows):
                                    se, so = T.simd.vld2(su[rr, 0], "DINTLV_B32")
                                    dpe, dpo = T.simd.vld2(du[rr, 0], "DINTLV_B32")
                                    pe = T.simd.vexpdif(
                                        T.simd.vmuls(se, T.float32(scale), full), le, full
                                    )
                                    po = T.simd.vexpdif(
                                        T.simd.vmuls(so, T.float32(scale), full), lo, full
                                    )
                                    if causal:
                                        pos = own + sub * rows + rr
                                        me = T.simd.update_mask(
                                            T.max(0, T.min(64, (pos - other + 1) // 2)), 32
                                        )
                                        mo = T.simd.update_mask(
                                            T.max(0, T.min(64, (pos - other) // 2)), 32
                                        )
                                        pe = T.simd.vsel(zero, pe, me)
                                        po = T.simd.vsel(zero, po, mo)
                                    if group < 3:
                                        active = T.simd.update_mask(
                                            T.if_then_else(it < useful_iterations, 64, 0), 32
                                        )
                                        pe = T.simd.vsel(pe, zero, active)
                                        po = T.simd.vsel(po, zero, active)
                                    dse = T.simd.vmul(
                                        pe,
                                        T.simd.vsub(
                                            T.simd.vmuls(dpe, T.float32(scale), full), de, full
                                        ),
                                        full,
                                    )
                                    dso = T.simd.vmul(
                                        po,
                                        T.simd.vsub(
                                            T.simd.vmuls(dpo, T.float32(scale), full), do, full
                                        ),
                                        full,
                                    )
                                    pe16 = T.simd.vcvt(
                                        pe, dtype, full, round="ROUND_R", sat=False, part=0
                                    )
                                    po16 = T.simd.vcvt(
                                        po, dtype, full, round="ROUND_R", sat=False, part=1
                                    )
                                    pmerged = T.simd.vor(
                                        T.reinterpret(pe16, "uint16x128"),
                                        T.reinterpret(po16, "uint16x128"),
                                        b16,
                                    )
                                    p_ptr = T.simd.vsstb(
                                        T.reinterpret(pmerged, dtype + "x128"),
                                        p_ptr,
                                        T.int32(rows + 1 << 16 | 1),
                                        b16,
                                        update=True,
                                    )
                                    dse16 = T.simd.vcvt(
                                        dse, dtype, full, round="ROUND_R", sat=False, part=0
                                    )
                                    dso16 = T.simd.vcvt(
                                        dso, dtype, full, round="ROUND_R", sat=False, part=1
                                    )
                                    dsmerged = T.simd.vor(
                                        T.reinterpret(dse16, "uint16x128"),
                                        T.reinterpret(dso16, "uint16x128"),
                                        b16,
                                    )
                                    ds_ptr = T.simd.vsstb(
                                        T.reinterpret(dsmerged, dtype + "x128"),
                                        ds_ptr,
                                        T.int32(rows + 1 << 16 | 1),
                                        b16,
                                        update=True,
                                    )
                                    if correct_dk:
                                        lowe = T.simd.vsub(
                                            dse, T.simd.vcvt(dse16, "float32", part=0), full
                                        )
                                        lowo = T.simd.vsub(
                                            dso, T.simd.vcvt(dso16, "float32", part=1), full
                                        )
                                        lowe16 = T.simd.vcvt(
                                            lowe, dtype, full, round="ROUND_R", sat=False, part=0
                                        )
                                        lowo16 = T.simd.vcvt(
                                            lowo, dtype, full, round="ROUND_R", sat=False, part=1
                                        )
                                        lowmerged = T.simd.vor(
                                            T.reinterpret(lowe16, "uint16x128"),
                                            T.reinterpret(lowo16, "uint16x128"),
                                            b16,
                                        )
                                        low_ptr = T.simd.vsstb(
                                            T.reinterpret(lowmerged, dtype + "x128"),
                                            low_ptr,
                                            T.int32(rows + 1 << 16 | 1),
                                            b16,
                                            update=True,
                                        )
                            T.dual_copy(deriv[:rows, :tile], ds_l1)
                            T.dual_copy(prob[:rows, :tile], p_l1)
                            if correct_dk:
                                T.dual_copy(ds_lo[:rows, :tile], ds_low_l1)
                        with T.Stage(1):
                            for _ in T.serial(1):
                                T.copy(p_l1, grad_a)
                                T.copy(right_dp, grad_b, transpose=True)
                                T.gemm(
                                    grad_a, grad_b, accum_v, transpose_B=True, clear_accum=it == 0
                                )
                            for _ in T.serial(1):
                                T.copy(ds_l1, grad_a)
                                T.copy(right_qk, grad_b, transpose=True)
                                T.gemm(grad_a, grad_b, accum, transpose_B=True, clear_accum=it == 0)
                            if correct_dk and (not causal or own_tile == 0):
                                for _ in T.serial(1):
                                    T.copy(ds_low_l1, grad_a)
                                    T.copy(right_qk, grad_b, transpose=True)
                                    T.gemm(
                                        grad_a, grad_b, accum, transpose_B=True, clear_accum=False
                                    )
                            for _ in T.serial(1):
                                T.copy(ds_l1, grad_a, transpose=True)
                                T.copy(left_qk, grad_b, transpose=True)
                                T.gemm(
                                    grad_a,
                                    grad_b,
                                    dprob,
                                    transpose_B=True,
                                    clear_accum=True,
                                    unit_flag_ctrl=3,
                                )
                                T.copy(
                                    dprob, dq_sum[b, other : other + tile, h, :], unit_flag_ctrl=3
                                )
                    T.set_atomic_none()
                    T.copy(accum, grad[b, own : own + tile, owner, :])
                    T.copy(accum_v, grad_v[b, own : own + tile, owner, :])

    return tilelang.compile(main, target="ascend", out_idx=[6, 7])


@functools.lru_cache(maxsize=64)
def _backward_mha_group128(
    batch, length, heads, kv_heads, dim, dtype, causal, wl, wr, scale, cap, kv_owner, fused=False
):
    assert kv_owner and fused, "This C75 builder is a fused KV-owned specialization"
    assert cap == 0 and wl < 0 and (wr < 0), "Window and softcap use the general kernel"
    assert dim == 128 and length % 128 == 0
    tile = 128
    tiles = (length + tile - 1) // tile
    sp = tiles * tile
    dp = (dim + 15) // 16 * 16
    assert heads == kv_heads and heads % 2 == 0
    group = 2
    owners = heads // group
    rows = tile // 2
    correct_dk = False
    dq_dtype = dtype
    logical_blocks = batch * owners * tiles
    cores = min(28, logical_blocks)
    loads = [0] * cores
    assignments = [[] for _ in range(cores)]
    for logical in range(logical_blocks):
        key_tile = logical // (batch * owners)
        core_id = min(range(cores), key=lambda c: (loads[c], len(assignments[c]), c))
        assignments[core_id].append(logical)
        loads[core_id] += group * (tiles - key_tile if causal else tiles)
    rounds = max(map(len, assignments))
    schedule = tuple(
        (
            assignments[c][w] if w < len(assignments[c]) else -1
            for w in range(rounds)
            for c in range(cores)
        )
    )

    def emit_lookup(first, end, indent):
        if end - first == 1:
            return " " * indent + "return " + str(schedule[first]) + ";\n"
        middle = (first + end) // 2
        return (
            " " * indent
            + "if (slot < "
            + str(middle)
            + ") {\n"
            + emit_lookup(first, middle, indent + 2)
            + " " * indent
            + "} else {\n"
            + emit_lookup(middle, end, indent + 2)
            + " " * indent
            + "}\n"
        )

    schedule_source = (
        "__aicore__ inline int gqa_mha_group128_work_id(int slot) {\n"
        + emit_lookup(0, len(schedule), 2)
        + "}\n"
    )

    @T.prim_func
    def main(
        q: T.Tensor((batch, sp, heads, dp), dtype),
        k: T.Tensor((batch, sp, kv_heads, dp), dtype),
        v: T.Tensor((batch, sp, kv_heads, dp), dtype),
        do: T.Tensor((batch, sp, heads, dp), dtype),
        log2: T.Tensor((batch, heads, sp), "float32"),
        o: T.Tensor((batch, sp, heads, dp), dtype),
        grad: T.Tensor((batch, sp, heads, dp), dtype),
        grad_v: T.Tensor((batch, sp, kv_heads, dp), dtype),
        dq_sum: T.Tensor((batch, sp, heads, dp), dq_dtype),
    ):
        with T.MixedKernel(cores) as (core, sub):
            T.import_source(schedule_source)
            for wave in T.serial(rounds):
                bx = T.call_extern("int32", "gqa_mha_group128_work_id", core + wave * cores)
                if bx >= 0:
                    b = bx // owners % batch
                    owner = bx % owners
                    own_tile = bx // (batch * owners)
                    own = own_tile * tile
                    left_qk = T.alloc_l1((group * tile, dp), dtype)
                    right_qk = T.alloc_l1((tile, dp), dtype)
                    left_dp = T.alloc_l1((group * tile, dp), dtype)
                    right_dp = T.alloc_l1((tile, dp), dtype)
                    ds_l1 = T.alloc_l1((tile, tile), dtype)
                    p_l1 = T.alloc_l1((tile, tile), dtype)
                    if correct_dk:
                        ds_low_l1 = T.alloc_l1((tile, tile), dtype)
                    grad_a = T.alloc_l0a((tile, tile), dtype)
                    grad_b = T.alloc_l0b((dp, tile), dtype)
                    score = T.alloc_l0c((tile, tile), "float32")
                    dprob = T.alloc_l0c((tile, tile), "float32")
                    accum = T.alloc_l0c((tile, dp), "float32")
                    accum_v = T.alloc_l0c((tile, dp), "float32")
                    su = T.alloc_shared((rows, tile), "float32")
                    du = T.alloc_shared((rows, tile), "float32")
                    prob = T.alloc_shared((rows + 1, tile), dtype)
                    deriv = T.alloc_shared((rows + 1, tile), dtype)
                    if correct_dk:
                        ds_lo = T.alloc_shared((rows + 1, tile), dtype)
                    T.annotate_layout(
                        {
                            prob: make_ascend_compact_nz_layout(prob),
                            deriv: make_ascend_compact_nz_layout(deriv),
                        }
                    )
                    if correct_dk:
                        T.annotate_layout({ds_lo: make_ascend_compact_nz_layout(ds_lo)})
                    ou = T.alloc_shared((tile, dp), dtype)
                    dou = T.alloc_shared((tile, dp), dtype)
                    lu = T.alloc_shared((tile,), "float32")
                    dl = T.alloc_shared((tile,), "float32")
                    T.annotate_buffer_versions(
                        {
                            left_qk: 1,
                            left_dp: 1,
                            right_qk: 4,
                            right_dp: 4,
                            ds_l1: 2,
                            p_l1: 2,
                            grad_a: 2,
                            grad_b: 2,
                            su: 2,
                            du: 2,
                            prob: 1,
                            deriv: 1,
                            ou: 1,
                            dou: 1,
                            lu: 2,
                            dl: 2,
                            dprob: (1, "auto"),
                            accum: 1,
                            accum_v: 1,
                        }
                    )
                    if correct_dk:
                        T.annotate_buffer_versions({ds_low_l1: 2, ds_lo: 1})
                    for g0 in T.serial(group):
                        T.copy(
                            k[b, own : own + tile, owner * group + g0, :],
                            left_qk[g0 * tile : (g0 + 1) * tile, :],
                        )
                        T.copy(
                            v[b, own : own + tile, owner * group + g0, :],
                            left_dp[g0 * tile : (g0 + 1) * tile, :],
                        )
                    begin = own_tile if causal else 0
                    limit = tiles
                    useful_iterations = group * (limit - begin)
                    for it in T.Pipelined(
                        T.max(3, useful_iterations) if group < 3 else useful_iterations,
                        num_stages=4,
                        annotations={"enable_offset": True},
                    ):
                        effective_it = T.min(it, useful_iterations - 1) if group < 3 else it
                        g = effective_it // (limit - begin)
                        j = begin + effective_it % (limit - begin)
                        h = owner * group + g
                        other = j * tile
                        with T.Stage(0):
                            T.copy(q[b, other : other + tile, h, :], right_qk)
                            T.copy(do[b, other : other + tile, h, :], right_dp)
                            for _ in T.serial(1):
                                T.copy(left_qk[g * tile : (g + 1) * tile, :], grad_a)
                                T.copy(right_qk, grad_b)
                                T.gemm(
                                    grad_a,
                                    grad_b,
                                    score,
                                    transpose_B=True,
                                    clear_accum=True,
                                    unit_flag_ctrl=3,
                                )
                                T.dual_copy(score, su, unit_flag_ctrl=3)
                            for _ in T.serial(1):
                                T.copy(left_dp[g * tile : (g + 1) * tile, :], grad_a)
                                T.copy(right_dp, grad_b)
                                T.gemm(
                                    grad_a,
                                    grad_b,
                                    dprob,
                                    transpose_B=True,
                                    clear_accum=True,
                                    unit_flag_ctrl=3,
                                )
                                T.dual_copy(dprob, du, unit_flag_ctrl=3)
                            T.copy(log2[b, h, other : other + tile], lu)
                            T.copy(o[b, other : other + tile, h, :], ou)
                            T.copy(do[b, other : other + tile, h, :], dou)
                            with T.SimdVF():
                                full_delta = T.simd.pset(32)
                                one_delta = T.simd.pset(32, "PAT_VL1")
                                for dr in T.serial(tile):
                                    oa = T.simd.vcvt(
                                        T.simd.vld(ou[dr, 0], dist="UNPK_B16"), "float32", part=0
                                    )
                                    ob = T.simd.vcvt(
                                        T.simd.vld(ou[dr, 64], dist="UNPK_B16"), "float32", part=0
                                    )
                                    da = T.simd.vcvt(
                                        T.simd.vld(dou[dr, 0], dist="UNPK_B16"), "float32", part=0
                                    )
                                    db = T.simd.vcvt(
                                        T.simd.vld(dou[dr, 64], dist="UNPK_B16"), "float32", part=0
                                    )
                                    product = T.simd.vadd(
                                        T.simd.vmul(oa, da, full_delta),
                                        T.simd.vmul(ob, db, full_delta),
                                        full_delta,
                                    )
                                    total = T.simd.vmuls(
                                        T.simd.vcadd(product, full_delta),
                                        T.float32(scale),
                                        one_delta,
                                    )
                                    T.simd.vsts(dl[dr], total, one_delta, dist="ONEPT_B32")
                            with T.SimdVF():
                                full = T.simd.pset(32, "PAT_ALL")
                                b16 = T.simd.pset(16, "PAT_VL128")
                                zero = T.simd.vdup(T.float32(0), "float32", full)
                                p_ptr = T.simd.make_ubuf_ptr(
                                    T.access_ptr(prob[0, 0], "w", rows + 1, tile), dtype
                                )
                                ds_ptr = T.simd.make_ubuf_ptr(
                                    T.access_ptr(deriv[0, 0], "w", rows + 1, tile), dtype
                                )
                                if correct_dk:
                                    low_ptr = T.simd.make_ubuf_ptr(
                                        T.access_ptr(ds_lo[0, 0], "w", rows + 1, tile), dtype
                                    )
                                le, lo = T.simd.vld2(lu[0], "DINTLV_B32")
                                inf = T.simd.vdup(T.infinity("float32"), "float32", full)
                                le = T.simd.vsel(
                                    inf, le, T.simd.vcmps(le, -T.infinity("float32"), full, op="eq")
                                )
                                lo = T.simd.vsel(
                                    inf, lo, T.simd.vcmps(lo, -T.infinity("float32"), full, op="eq")
                                )
                                de, do = T.simd.vld2(dl[0], "DINTLV_B32")
                                for rr in T.serial(rows):
                                    se, so = T.simd.vld2(su[rr, 0], "DINTLV_B32")
                                    dpe, dpo = T.simd.vld2(du[rr, 0], "DINTLV_B32")
                                    pe = T.simd.vexpdif(
                                        T.simd.vmuls(se, T.float32(scale), full), le, full
                                    )
                                    po = T.simd.vexpdif(
                                        T.simd.vmuls(so, T.float32(scale), full), lo, full
                                    )
                                    if causal:
                                        pos = own + sub * rows + rr
                                        me = T.simd.update_mask(
                                            T.max(0, T.min(64, (pos - other + 1) // 2)), 32
                                        )
                                        mo = T.simd.update_mask(
                                            T.max(0, T.min(64, (pos - other) // 2)), 32
                                        )
                                        pe = T.simd.vsel(zero, pe, me)
                                        po = T.simd.vsel(zero, po, mo)
                                    if group < 3:
                                        active = T.simd.update_mask(
                                            T.if_then_else(it < useful_iterations, 64, 0), 32
                                        )
                                        pe = T.simd.vsel(pe, zero, active)
                                        po = T.simd.vsel(po, zero, active)
                                    dse = T.simd.vmul(
                                        pe,
                                        T.simd.vsub(
                                            T.simd.vmuls(dpe, T.float32(scale), full), de, full
                                        ),
                                        full,
                                    )
                                    dso = T.simd.vmul(
                                        po,
                                        T.simd.vsub(
                                            T.simd.vmuls(dpo, T.float32(scale), full), do, full
                                        ),
                                        full,
                                    )
                                    pe16 = T.simd.vcvt(
                                        pe, dtype, full, round="ROUND_R", sat=False, part=0
                                    )
                                    po16 = T.simd.vcvt(
                                        po, dtype, full, round="ROUND_R", sat=False, part=1
                                    )
                                    pmerged = T.simd.vor(
                                        T.reinterpret(pe16, "uint16x128"),
                                        T.reinterpret(po16, "uint16x128"),
                                        b16,
                                    )
                                    p_ptr = T.simd.vsstb(
                                        T.reinterpret(pmerged, dtype + "x128"),
                                        p_ptr,
                                        T.int32(rows + 1 << 16 | 1),
                                        b16,
                                        update=True,
                                    )
                                    dse16 = T.simd.vcvt(
                                        dse, dtype, full, round="ROUND_R", sat=False, part=0
                                    )
                                    dso16 = T.simd.vcvt(
                                        dso, dtype, full, round="ROUND_R", sat=False, part=1
                                    )
                                    dsmerged = T.simd.vor(
                                        T.reinterpret(dse16, "uint16x128"),
                                        T.reinterpret(dso16, "uint16x128"),
                                        b16,
                                    )
                                    ds_ptr = T.simd.vsstb(
                                        T.reinterpret(dsmerged, dtype + "x128"),
                                        ds_ptr,
                                        T.int32(rows + 1 << 16 | 1),
                                        b16,
                                        update=True,
                                    )
                                    if correct_dk:
                                        lowe = T.simd.vsub(
                                            dse, T.simd.vcvt(dse16, "float32", part=0), full
                                        )
                                        lowo = T.simd.vsub(
                                            dso, T.simd.vcvt(dso16, "float32", part=1), full
                                        )
                                        lowe16 = T.simd.vcvt(
                                            lowe, dtype, full, round="ROUND_R", sat=False, part=0
                                        )
                                        lowo16 = T.simd.vcvt(
                                            lowo, dtype, full, round="ROUND_R", sat=False, part=1
                                        )
                                        lowmerged = T.simd.vor(
                                            T.reinterpret(lowe16, "uint16x128"),
                                            T.reinterpret(lowo16, "uint16x128"),
                                            b16,
                                        )
                                        low_ptr = T.simd.vsstb(
                                            T.reinterpret(lowmerged, dtype + "x128"),
                                            low_ptr,
                                            T.int32(rows + 1 << 16 | 1),
                                            b16,
                                            update=True,
                                        )
                            T.dual_copy(deriv[:rows, :tile], ds_l1)
                            T.dual_copy(prob[:rows, :tile], p_l1)
                            if correct_dk:
                                T.dual_copy(ds_lo[:rows, :tile], ds_low_l1)
                        with T.Stage(1):
                            for _ in T.serial(1):
                                T.copy(p_l1, grad_a)
                                T.copy(right_dp, grad_b, transpose=True)
                                T.gemm(
                                    grad_a,
                                    grad_b,
                                    accum_v,
                                    transpose_B=True,
                                    clear_accum=j == begin,
                                )
                            for _ in T.serial(1):
                                T.copy(ds_l1, grad_a)
                                T.copy(right_qk, grad_b, transpose=True)
                                T.gemm(
                                    grad_a, grad_b, accum, transpose_B=True, clear_accum=j == begin
                                )
                            if correct_dk and (not causal or own_tile == 0):
                                for _ in T.serial(1):
                                    T.copy(ds_low_l1, grad_a)
                                    T.copy(right_qk, grad_b, transpose=True)
                                    T.gemm(
                                        grad_a, grad_b, accum, transpose_B=True, clear_accum=False
                                    )
                            for _ in T.serial(1):
                                T.copy(ds_l1, grad_a, transpose=True)
                                T.copy(
                                    left_qk[g * tile : (g + 1) * tile, :], grad_b, transpose=True
                                )
                                T.gemm(
                                    grad_a,
                                    grad_b,
                                    dprob,
                                    transpose_B=True,
                                    clear_accum=True,
                                    unit_flag_ctrl=3,
                                )
                                T.set_atomic("add", dq_dtype)
                                T.copy(
                                    dprob, dq_sum[b, other : other + tile, h, :], unit_flag_ctrl=3
                                )
                                T.set_atomic_none()
                            if it < useful_iterations and j == limit - 1:
                                T.copy(accum, grad[b, own : own + tile, h, :])
                                T.copy(accum_v, grad_v[b, own : own + tile, h, :])

    return tilelang.compile(main, target="ascend", out_idx=[6, 7])


@functools.lru_cache(maxsize=32)
def _scaled_delta(batch, length, heads, dim, scale, dtype):
    assert dim == 128
    tile = 128
    chunks = (dim + 63) // 64
    tiles_per_head = (length + tile - 1) // tile
    tiles = batch * heads * tiles_per_head

    @T.prim_func
    def main(
        o: T.Tensor((batch, length, heads, dim), dtype),
        do: T.Tensor((batch, length, heads, dim), dtype),
        delta: T.Tensor((batch, heads, length), "float32"),
        dq_zero: T.Tensor((batch, length, heads, dim), dtype),
    ):
        with T.Kernel(tiles) as bx:
            b = bx // (heads * tiles_per_head)
            h = bx // tiles_per_head % heads
            first = bx % tiles_per_head * tile
            used = T.min(tile, length - first)
            x = T.alloc_shared((tile, chunks * 64), dtype)
            dy = T.alloc_shared((tile, chunks * 64), dtype)
            d = T.alloc_shared((tile,), "float32")
            T.copy(o[b, first : first + used, h, :], x[:used, :dim])
            T.copy(do[b, first : first + used, h, :], dy[:used, :dim])
            with T.SimdVF():
                full = T.simd.pset(32)
                one = T.simd.pset(32, "PAT_VL1")
                for r in T.serial(used):
                    acc = T.simd.alloc_local((1,), "float32")
                    acc[0] = T.simd.vdup(T.float32(0), "float32", full)
                    for v in T.serial(chunks):
                        mask = T.simd.update_mask(T.min(64, dim - 64 * v), 32)
                        a = T.simd.vcvt(
                            T.simd.vld(x[r, v * 64], dist="UNPK_B16"), "float32", part=0
                        )
                        g = T.simd.vcvt(
                            T.simd.vld(dy[r, v * 64], dist="UNPK_B16"),
                            "float32",
                            part=0,
                        )
                        acc[0] = T.simd.vadd(acc[0], T.simd.vmul(a, g, mask), full)
                    total = T.simd.vmuls(T.simd.vcadd(acc[0], full), T.float32(scale), one)
                    T.simd.vsts(d[r], total, one, dist="ONEPT_B32")
            T.copy(d[:used], delta[b, h, first : first + used])
            with T.SimdVF():
                zero_mask = T.simd.pset(16, "PAT_ALL")
                zeros = T.simd.vdup(T.cast(0, dtype), dtype, zero_mask)
                for r in T.serial(used):
                    T.simd.vsts(x[r, 0], zeros, zero_mask, dist="NORM_B16")
            T.copy(x[:used, :dim], dq_zero[b, first : first + used, h, :])

    return tilelang.compile(main, target="ascend", out_idx=[2, 3])


@functools.lru_cache(maxsize=64)
def _backward_mha_global_delta(
    batch, length, heads, kv_heads, dim, dtype, causal, wl, wr, scale, cap, kv_owner, fused=False
):
    assert kv_owner and fused, "This C75 builder is a fused KV-owned specialization"
    assert cap == 0 and wl < 0 and (wr < 0), "Window and softcap use the general kernel"
    assert dim == 128 and length % 128 == 0
    tile = 128
    tiles = (length + tile - 1) // tile
    sp = tiles * tile
    dp = (dim + 15) // 16 * 16
    assert heads == kv_heads and heads % 2 == 0
    group = 2
    owners = heads // group
    rows = tile // 2
    correct_dk = False
    dq_dtype = dtype
    logical_blocks = batch * owners * tiles
    cores = min(28, logical_blocks)
    loads = [0] * cores
    assignments = [[] for _ in range(cores)]
    for logical in range(logical_blocks):
        key_tile = logical // (batch * owners)
        core_id = min(range(cores), key=lambda c: (loads[c], len(assignments[c]), c))
        assignments[core_id].append(logical)
        loads[core_id] += group * (tiles - key_tile if causal else tiles)
    rounds = max(map(len, assignments))
    schedule = tuple(
        (
            assignments[c][w] if w < len(assignments[c]) else -1
            for w in range(rounds)
            for c in range(cores)
        )
    )

    def emit_lookup(first, end, indent):
        if end - first == 1:
            return " " * indent + "return " + str(schedule[first]) + ";\n"
        middle = (first + end) // 2
        return (
            " " * indent
            + "if (slot < "
            + str(middle)
            + ") {\n"
            + emit_lookup(first, middle, indent + 2)
            + " " * indent
            + "} else {\n"
            + emit_lookup(middle, end, indent + 2)
            + " " * indent
            + "}\n"
        )

    schedule_source = (
        "__aicore__ inline int gqa_mha_group128_work_id(int slot) {\n"
        + emit_lookup(0, len(schedule), 2)
        + "}\n"
    )

    @T.prim_func
    def main(
        q: T.Tensor((batch, sp, heads, dp), dtype),
        k: T.Tensor((batch, sp, kv_heads, dp), dtype),
        v: T.Tensor((batch, sp, kv_heads, dp), dtype),
        do: T.Tensor((batch, sp, heads, dp), dtype),
        log2: T.Tensor((batch, heads, sp), "float32"),
        scaled_delta: T.Tensor((batch, heads, sp), "float32"),
        grad: T.Tensor((batch, sp, heads, dp), dtype),
        grad_v: T.Tensor((batch, sp, kv_heads, dp), dtype),
        dq_sum: T.Tensor((batch, sp, heads, dp), dq_dtype),
    ):
        with T.MixedKernel(cores) as (core, sub):
            T.import_source(schedule_source)
            for wave in T.serial(rounds):
                bx = T.call_extern("int32", "gqa_mha_group128_work_id", core + wave * cores)
                if bx >= 0:
                    b = bx // owners % batch
                    owner = bx % owners
                    own_tile = bx // (batch * owners)
                    own = own_tile * tile
                    left_qk = T.alloc_l1((group * tile, dp), dtype)
                    right_qk = T.alloc_l1((tile, dp), dtype)
                    left_dp = T.alloc_l1((group * tile, dp), dtype)
                    right_dp = T.alloc_l1((tile, dp), dtype)
                    ds_l1 = T.alloc_l1((tile, tile), dtype)
                    p_l1 = T.alloc_l1((tile, tile), dtype)
                    if correct_dk:
                        ds_low_l1 = T.alloc_l1((tile, tile), dtype)
                    grad_a = T.alloc_l0a((tile, tile), dtype)
                    grad_b = T.alloc_l0b((dp, tile), dtype)
                    score = T.alloc_l0c((tile, tile), "float32")
                    dprob = T.alloc_l0c((tile, tile), "float32")
                    accum = T.alloc_l0c((tile, dp), "float32")
                    accum_v = T.alloc_l0c((tile, dp), "float32")
                    su = T.alloc_shared((rows, tile), "float32")
                    du = T.alloc_shared((rows, tile), "float32")
                    prob = T.alloc_shared((rows + 1, tile), dtype)
                    deriv = T.alloc_shared((rows + 1, tile), dtype)
                    if correct_dk:
                        ds_lo = T.alloc_shared((rows + 1, tile), dtype)
                    T.annotate_layout(
                        {
                            prob: make_ascend_compact_nz_layout(prob),
                            deriv: make_ascend_compact_nz_layout(deriv),
                        }
                    )
                    if correct_dk:
                        T.annotate_layout({ds_lo: make_ascend_compact_nz_layout(ds_lo)})
                    lu = T.alloc_shared((tile,), "float32")
                    dl = T.alloc_shared((tile,), "float32")
                    T.annotate_buffer_versions(
                        {
                            left_qk: 1,
                            left_dp: 1,
                            right_qk: 4,
                            right_dp: 4,
                            ds_l1: 2,
                            p_l1: 2,
                            grad_a: 2,
                            grad_b: 2,
                            su: 2,
                            du: 2,
                            prob: 1,
                            deriv: 1,
                            lu: 2,
                            dl: 2,
                            dprob: (1, "auto"),
                            accum: 1,
                            accum_v: 1,
                        }
                    )
                    if correct_dk:
                        T.annotate_buffer_versions({ds_low_l1: 2, ds_lo: 1})
                    for g0 in T.serial(group):
                        T.copy(
                            k[b, own : own + tile, owner * group + g0, :],
                            left_qk[g0 * tile : (g0 + 1) * tile, :],
                        )
                        T.copy(
                            v[b, own : own + tile, owner * group + g0, :],
                            left_dp[g0 * tile : (g0 + 1) * tile, :],
                        )
                    begin = own_tile if causal else 0
                    limit = tiles
                    useful_iterations = group * (limit - begin)
                    for it in T.Pipelined(
                        T.max(3, useful_iterations) if group < 3 else useful_iterations,
                        num_stages=4,
                        annotations={"enable_offset": True},
                    ):
                        effective_it = T.min(it, useful_iterations - 1) if group < 3 else it
                        g = effective_it // (limit - begin)
                        j = begin + effective_it % (limit - begin)
                        h = owner * group + g
                        other = j * tile
                        with T.Stage(0):
                            T.copy(q[b, other : other + tile, h, :], right_qk)
                            T.copy(do[b, other : other + tile, h, :], right_dp)
                            for _ in T.serial(1):
                                T.copy(left_qk[g * tile : (g + 1) * tile, :], grad_a)
                                T.copy(right_qk, grad_b)
                                T.gemm(
                                    grad_a,
                                    grad_b,
                                    score,
                                    transpose_B=True,
                                    clear_accum=True,
                                    unit_flag_ctrl=3,
                                )
                                T.dual_copy(score, su, unit_flag_ctrl=3)
                            for _ in T.serial(1):
                                T.copy(left_dp[g * tile : (g + 1) * tile, :], grad_a)
                                T.copy(right_dp, grad_b)
                                T.gemm(
                                    grad_a,
                                    grad_b,
                                    dprob,
                                    transpose_B=True,
                                    clear_accum=True,
                                    unit_flag_ctrl=3,
                                )
                                T.dual_copy(dprob, du, unit_flag_ctrl=3)
                            T.copy(log2[b, h, other : other + tile], lu)
                            T.copy(scaled_delta[b, h, other : other + tile], dl)
                            with T.SimdVF():
                                full = T.simd.pset(32, "PAT_ALL")
                                b16 = T.simd.pset(16, "PAT_VL128")
                                zero = T.simd.vdup(T.float32(0), "float32", full)
                                p_ptr = T.simd.make_ubuf_ptr(
                                    T.access_ptr(prob[0, 0], "w", rows + 1, tile), dtype
                                )
                                ds_ptr = T.simd.make_ubuf_ptr(
                                    T.access_ptr(deriv[0, 0], "w", rows + 1, tile), dtype
                                )
                                if correct_dk:
                                    low_ptr = T.simd.make_ubuf_ptr(
                                        T.access_ptr(ds_lo[0, 0], "w", rows + 1, tile), dtype
                                    )
                                le, lo = T.simd.vld2(lu[0], "DINTLV_B32")
                                inf = T.simd.vdup(T.infinity("float32"), "float32", full)
                                le = T.simd.vsel(
                                    inf, le, T.simd.vcmps(le, -T.infinity("float32"), full, op="eq")
                                )
                                lo = T.simd.vsel(
                                    inf, lo, T.simd.vcmps(lo, -T.infinity("float32"), full, op="eq")
                                )
                                de, delta_odd = T.simd.vld2(dl[0], "DINTLV_B32")
                                for rr in T.serial(rows):
                                    se, so = T.simd.vld2(su[rr, 0], "DINTLV_B32")
                                    dpe, dpo = T.simd.vld2(du[rr, 0], "DINTLV_B32")
                                    pe = T.simd.vexpdif(
                                        T.simd.vmuls(se, T.float32(scale), full), le, full
                                    )
                                    po = T.simd.vexpdif(
                                        T.simd.vmuls(so, T.float32(scale), full), lo, full
                                    )
                                    if causal:
                                        pos = own + sub * rows + rr
                                        me = T.simd.update_mask(
                                            T.max(0, T.min(64, (pos - other + 1) // 2)), 32
                                        )
                                        mo = T.simd.update_mask(
                                            T.max(0, T.min(64, (pos - other) // 2)), 32
                                        )
                                        pe = T.simd.vsel(zero, pe, me)
                                        po = T.simd.vsel(zero, po, mo)
                                    if group < 3:
                                        active = T.simd.update_mask(
                                            T.if_then_else(it < useful_iterations, 64, 0), 32
                                        )
                                        pe = T.simd.vsel(pe, zero, active)
                                        po = T.simd.vsel(po, zero, active)
                                    dse = T.simd.vmul(
                                        pe,
                                        T.simd.vsub(
                                            T.simd.vmuls(dpe, T.float32(scale), full), de, full
                                        ),
                                        full,
                                    )
                                    dso = T.simd.vmul(
                                        po,
                                        T.simd.vsub(
                                            T.simd.vmuls(dpo, T.float32(scale), full),
                                            delta_odd,
                                            full,
                                        ),
                                        full,
                                    )
                                    pe16 = T.simd.vcvt(
                                        pe, dtype, full, round="ROUND_R", sat=False, part=0
                                    )
                                    po16 = T.simd.vcvt(
                                        po, dtype, full, round="ROUND_R", sat=False, part=1
                                    )
                                    pmerged = T.simd.vor(
                                        T.reinterpret(pe16, "uint16x128"),
                                        T.reinterpret(po16, "uint16x128"),
                                        b16,
                                    )
                                    p_ptr = T.simd.vsstb(
                                        T.reinterpret(pmerged, dtype + "x128"),
                                        p_ptr,
                                        T.int32(rows + 1 << 16 | 1),
                                        b16,
                                        update=True,
                                    )
                                    dse16 = T.simd.vcvt(
                                        dse, dtype, full, round="ROUND_R", sat=False, part=0
                                    )
                                    dso16 = T.simd.vcvt(
                                        dso, dtype, full, round="ROUND_R", sat=False, part=1
                                    )
                                    dsmerged = T.simd.vor(
                                        T.reinterpret(dse16, "uint16x128"),
                                        T.reinterpret(dso16, "uint16x128"),
                                        b16,
                                    )
                                    ds_ptr = T.simd.vsstb(
                                        T.reinterpret(dsmerged, dtype + "x128"),
                                        ds_ptr,
                                        T.int32(rows + 1 << 16 | 1),
                                        b16,
                                        update=True,
                                    )
                                    if correct_dk:
                                        lowe = T.simd.vsub(
                                            dse, T.simd.vcvt(dse16, "float32", part=0), full
                                        )
                                        lowo = T.simd.vsub(
                                            dso, T.simd.vcvt(dso16, "float32", part=1), full
                                        )
                                        lowe16 = T.simd.vcvt(
                                            lowe, dtype, full, round="ROUND_R", sat=False, part=0
                                        )
                                        lowo16 = T.simd.vcvt(
                                            lowo, dtype, full, round="ROUND_R", sat=False, part=1
                                        )
                                        lowmerged = T.simd.vor(
                                            T.reinterpret(lowe16, "uint16x128"),
                                            T.reinterpret(lowo16, "uint16x128"),
                                            b16,
                                        )
                                        low_ptr = T.simd.vsstb(
                                            T.reinterpret(lowmerged, dtype + "x128"),
                                            low_ptr,
                                            T.int32(rows + 1 << 16 | 1),
                                            b16,
                                            update=True,
                                        )
                            T.dual_copy(deriv[:rows, :tile], ds_l1)
                            T.dual_copy(prob[:rows, :tile], p_l1)
                            if correct_dk:
                                T.dual_copy(ds_lo[:rows, :tile], ds_low_l1)
                        with T.Stage(1):
                            for _ in T.serial(1):
                                T.copy(p_l1, grad_a)
                                T.copy(right_dp, grad_b, transpose=True)
                                T.gemm(
                                    grad_a,
                                    grad_b,
                                    accum_v,
                                    transpose_B=True,
                                    clear_accum=j == begin,
                                )
                            for _ in T.serial(1):
                                T.copy(ds_l1, grad_a)
                                T.copy(right_qk, grad_b, transpose=True)
                                T.gemm(
                                    grad_a, grad_b, accum, transpose_B=True, clear_accum=j == begin
                                )
                            if correct_dk and (not causal or own_tile == 0):
                                for _ in T.serial(1):
                                    T.copy(ds_low_l1, grad_a)
                                    T.copy(right_qk, grad_b, transpose=True)
                                    T.gemm(
                                        grad_a, grad_b, accum, transpose_B=True, clear_accum=False
                                    )
                            for _ in T.serial(1):
                                T.copy(ds_l1, grad_a, transpose=True)
                                T.copy(
                                    left_qk[g * tile : (g + 1) * tile, :], grad_b, transpose=True
                                )
                                T.gemm(
                                    grad_a,
                                    grad_b,
                                    dprob,
                                    transpose_B=True,
                                    clear_accum=True,
                                    unit_flag_ctrl=3,
                                )
                                T.set_atomic("add", dq_dtype)
                                T.copy(
                                    dprob, dq_sum[b, other : other + tile, h, :], unit_flag_ctrl=3
                                )
                                T.set_atomic_none()
                            if it < useful_iterations and j == limit - 1:
                                T.copy(accum, grad[b, own : own + tile, h, :])
                                T.copy(accum_v, grad_v[b, own : own + tile, h, :])

    return tilelang.compile(main, target="ascend", out_idx=[6, 7])

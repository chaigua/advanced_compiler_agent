"""Fused paired-head SSD chunk-state specialization for Ascend 950."""

import functools

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout


@functools.lru_cache(maxsize=64)
def _build_m128(B, NC, Q, H, P, G, N, dtype, has_seq_idx, cube_cores):
    K, KH, M, CM = 256, 128, 128, 64
    PAIRS = H // 2
    TOTAL_PAIRS = B * NC * PAIRS
    GRID = min(cube_cores, TOTAL_PAIRS)
    PER_CORE = (TOTAL_PAIRS + GRID - 1) // GRID
    CHUNK_ROUNDS = (PER_CORE + PAIRS - 2) // PAIRS + 1
    # Bound resident metadata so the two X/NZ epochs fit alongside it in UB.
    RESIDENT_META = H <= 96
    META_HEADS = H if RESIDENT_META else 2

    @T.macro
    def metadata_load(b, c, begin, end, sid, dt, dA, dt_ub, da_ub, end_da_ub):
        T.copy(
            dt[b, begin * 2 : end * 2, c * K + sid * KH : c * K + (sid + 1) * KH],
            dt_ub[begin * 2 : end * 2, 0:KH],
        )
        T.copy(
            dA[b, begin * 2 : end * 2, c * K + sid * KH : c * K + (sid + 1) * KH],
            da_ub[begin * 2 : end * 2, 0:KH],
        )
        T.copy(
            dA[b, begin * 2 : end * 2, (c + 1) * K - 1 : (c + 1) * K],
            end_da_ub[begin * 2 : end * 2, 0:1],
        )

    @T.macro
    def metadata_load_pair(b, c, h, sid, dt, dA, dt_ub, da_ub, end_da_ub):
        for head in T.serial(2):
            T.copy(dt[b, h + head, c, sid * KH : (sid + 1) * KH], dt_ub[head, 0:KH])
            T.copy(dA[b, h + head, c, sid * KH : (sid + 1) * KH], da_ub[head, 0:KH])
            T.copy(dA[b, h + head, c, K - 1 : K], end_da_ub[head, 0:1])

    @T.macro
    def load_chunk_mask(b, c, sid, seq_idx, seq_ub, end_seq_ub):
        # Chunk metadata is invariant across every head pair.
        if has_seq_idx:
            T.copy(seq_idx[b, c * K + sid * KH : c * K + (sid + 1) * KH], seq_ub)
            T.copy(seq_idx[b, (c + 1) * K - 1 : (c + 1) * K], end_seq_ub[0:1])

    @T.macro
    def metadata_weights(h, dt_ub, da_ub, end_da_ub, seq_ub, end_seq_ub, weights):
        with T.SimdVF():
            full = S.pset(32)
            zero = S.vdup(T.float32(0), "float32", full)
            if has_seq_idx:
                end_id = S.vld(end_seq_ub[0], "BRC_B32")
                nonnegative = S.vcmps(end_id, T.int32(0), full, "ge")
            for head in range(2):
                end_da = S.vld(end_da_ub[h + head, 0], "BRC_B32")
                for block in range(KH // 64):
                    delta = S.vsub(end_da, S.vld(da_ub[h + head, block * 64]), full)
                    weight = S.vmul(
                        S.vexp(S.vmin(delta, zero, full), full),
                        S.vld(dt_ub[h + head, block * 64]),
                        full,
                    )
                    if has_seq_idx:
                        same = S.vcmp(S.vld(seq_ub[block * 64]), end_id, full, "eq")
                        weight = S.vsel(weight, zero, S.pand(same, nonnegative, full))
                    S.vsts(weights[head, block * 64], weight, full)
            # Explicit SIMD store-to-load visibility, including the next VF.
            S.mem_bar("VST_VLD")

    @T.macro
    def load_x(b, c, h, sid, x_flat, raw_x):
        # X is consumed once; leave L2 capacity for the FP32 output and shared B.
        T.copy(
            x_flat[b, c * K + sid * KH : c * K + (sid + 1) * KH, h * P : (h + 2) * P],
            raw_x,
            l2_cache_ctrl="NOTALLOC_KEEP",
        )

    @T.macro
    def pack_weighted_nz(raw_x, weights, scaled_nz):
        # Final ROUND_R values go directly to the compact-NZ transfer layout.
        with T.SimdVF():
            full = S.pset(32)
            packed_mask = S.pset(16)
            nz_ptr = S.make_ubuf_ptr(T.access_ptr(scaled_nz[0, 0], "w", KH + 1, M), dtype)
            for k in range(KH):
                x0 = S.vcvt(S.vld(raw_x[k, 0], "UNPK_B16"), "float32", full)
                x1 = S.vcvt(S.vld(raw_x[k, P], "UNPK_B16"), "float32", full)
                product0 = S.vmul(x0, S.vld(weights[0, k], "BRC_B32"), full)
                product1 = S.vmul(x1, S.vld(weights[1, k], "BRC_B32"), full)
                rounded0 = S.vcvt(product0, dtype, full, round="ROUND_R", sat=False, part=0)
                rounded1 = S.vcvt(product1, dtype, full, round="ROUND_R", sat=False, part=0)
                # PART_EVEN puts 64 values at even B16 lanes. Join both heads.
                packed, unused = S.vdintlv(rounded0, rounded1)
                nz_ptr = S.vsstb(
                    packed, nz_ptr, T.int32(((KH + 1) << 16) | 1), packed_mask, update=True
                )
            S.mem_bar("VST_VLD")

    @T.macro
    def load_resident_b(b, c, Bmat, b_l1, b_l0):
        # Reuse B across the core's contiguous head interval within this chunk.
        T.copy(Bmat[b, c * K : (c + 1) * K, 0, 0:N], b_l1, transpose=True)
        T.copy(b_l1, b_l0)

    @T.macro
    def publish_a(scaled_nz, a_l1):
        T.dual_copy(scaled_nz[0:KH, 0:M], a_l1)

    @T.macro
    def write_result(job, subhead, acc, out_flat):
        T.copy(
            acc,
            out_flat[job * M + subhead * CM : job * M + (subhead + 1) * CM, 0:N],
            unit_flag_ctrl=3,
        )

    @T.prim_func
    def ssd_chunk_state_fwd(
        x: T.Tensor((B, NC * Q, H, P), dtype),
        Bmat: T.Tensor((B, NC * Q, G, N), dtype),
        dt: T.Tensor((B, H, NC, Q), "float32"),
        dA: T.Tensor((B, H, NC, Q), "float32"),
        seq_idx: T.Tensor((B, NC * Q), "int32"),
        states: T.Tensor((B, NC, H, P, N), "float32"),
    ):
        dt_flat = T.decl_buffer((B, H, NC * K), "float32", data=dt.data)
        da_flat = T.decl_buffer((B, H, NC * K), "float32", data=dA.data)
        x_flat = T.decl_buffer((B, NC * Q, H * P), dtype, data=x.data)
        out_flat = T.decl_buffer((B * NC * H * P, N), "float32", data=states.data)
        with T.MixedKernel(GRID, sids=2) as (bx, sid):
            raw_x = T.alloc_shared((KH, M), dtype)
            scaled_nz = T.alloc_shared((KH + 1, M), dtype)
            T.annotate_layout({scaled_nz: make_ascend_compact_nz_layout(scaled_nz)})
            dt_ub = T.alloc_shared((META_HEADS, KH), "float32")
            da_ub = T.alloc_shared((META_HEADS, KH), "float32")
            end_da_ub = T.alloc_shared((META_HEADS, 8), "float32")
            weights = T.alloc_shared((2, KH), "float32")
            seq_ub = T.alloc_shared((KH,), "int32")
            end_seq_ub = T.alloc_shared((8,), "int32")
            a_l1 = T.alloc_l1((K, M), dtype)
            b_l1 = T.alloc_l1((N, K), dtype)
            a_l0 = T.alloc_l0a((CM, K), dtype)
            b_l0 = T.alloc_l0b((N, K), dtype)
            acc = T.alloc_l0c((CM, N), "float32")
            # B is invariant throughout the head pipeline; L0B fills its 64KiB pool.
            T.annotate_buffer_versions(
                {
                    b_l1: 1,
                    b_l0: 1,
                    # The inner subhead clock owns two 32KiB L0A epochs.
                    a_l0: (2, "iteration"),
                    # Small head sets keep metadata resident; larger sets stream pairs.
                    dt_ub: 1 if RESIDENT_META else (2, "iteration"),
                    da_ub: 1 if RESIDENT_META else (2, "iteration"),
                    end_da_ub: 1 if RESIDENT_META else (2, "iteration"),
                    # Both weights accesses are ordered tasks on PIPE_V at stage 1.
                    weights: 1,
                    # Per-chunk resident data, not head-turn scratch.
                    seq_ub: 1,
                    end_seq_ub: 1,
                    raw_x: (2, "iteration"),
                    scaled_nz: (2, "iteration"),
                    a_l1: (2, "iteration"),
                    acc: (2, "iteration"),
                }
            )
            # Give each core a contiguous interval of head pairs; reload B only at chunk boundaries.
            first = bx * TOTAL_PAIRS // GRID
            last = (bx + 1) * TOTAL_PAIRS // GRID
            for chunk_round in T.serial(CHUNK_ROUNDS):
                chunk = first // PAIRS + chunk_round
                begin = T.max(first - chunk * PAIRS, 0)
                end = T.min(last - chunk * PAIRS, PAIRS)
                if begin < end:
                    c = chunk % NC
                    b = chunk // NC
                    load_resident_b(b, c, Bmat, b_l1, b_l0)
                    load_chunk_mask(b, c, sid, seq_idx, seq_ub, end_seq_ub)
                    if RESIDENT_META:
                        metadata_load(
                            b, c, begin, end, sid, dt_flat, da_flat, dt_ub, da_ub, end_da_ub
                        )
                    for head_turn in T.Pipelined(
                        end - begin, num_stages=2, annotations={"enable_offset": True}
                    ):
                        pair = begin + head_turn
                        h = pair * 2
                        output_job = chunk * PAIRS + pair
                        # One lookahead epoch: DMA may prepare i+1 while SIMD consumes i.
                        with T.Stage(0):
                            load_x(b, c, h, sid, x_flat, raw_x)
                            if not RESIDENT_META:
                                metadata_load_pair(b, c, h, sid, dt, dA, dt_ub, da_ub, end_da_ub)
                        with T.Stage(1):
                            metadata_weights(
                                h if RESIDENT_META else 0,
                                dt_ub,
                                da_ub,
                                end_da_ub,
                                seq_ub,
                                end_seq_ub,
                                weights,
                            )
                            pack_weighted_nz(raw_x, weights, scaled_nz)
                            publish_a(scaled_nz, a_l1)
                        with T.Stage(2):
                            # A-L1 remains owned by the complete pair, covering both readers.
                            for subhead in T.Pipelined(
                                2, num_stages=2, annotations={"enable_offset": True}
                            ):
                                with T.Stage(0):
                                    T.copy(
                                        a_l1[0:K, subhead * CM : (subhead + 1) * CM],
                                        a_l0,
                                        transpose=True,
                                    )
                                with T.Stage(1):
                                    # Pair MAD and Fixpipe at hardware block granularity.
                                    T.gemm(
                                        a_l0,
                                        b_l0,
                                        acc,
                                        transpose_B=True,
                                        clear_accum=True,
                                        unit_flag_ctrl=3,
                                    )
                                    write_result(output_job, subhead, acc, out_flat)

    return tilelang.compile(ssd_chunk_state_fwd, target="ascend", out_idx=[5])

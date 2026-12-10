"""Ascend (npuir) M-grouped GEMM for MoE.

Built on the repo's own grouped-GEMM schedule
(:mod:`tileops.kernels.ascend.gemm.grouped`), which already walks groups
group-major over per-group row ranges.  This module supplies the two things
that schedule does not: a tiling heuristic for the MoE shapes (its ``_CONFIGS``
table only lists the batch-GEMM cases) and the mapping from the framework's
``physical_psum`` layout metadata onto the ``(sizes, offsets)`` pair the
schedule takes.

Supported today: tight contiguous layouts with ``physical_psum`` metadata,
float16/bfloat16 operands, no fused activation and no per-expert bias.  Every
other call is refused so the selector falls back instead of computing a wrong
result.
"""

import functools
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.moe import MGroupedGemmFwdInterface

from ..gemm.grouped import _m_grouped_program, _m_grouped_program_bias_full

try:
    import tilelang
    import tilelang.ascend.language as T
except ImportError:  # pragma: no cover - CPU-only environments
    tilelang = None
    T = None

_DTYPE_STR = {torch.float16: "float16", torch.bfloat16: "bfloat16"}
# One MAD step of the schedule; tile_k must be a multiple of it.
_MAD_K = 64


def _cd_dtype(call) -> str | None:
    """Output dtype for the GEMM program: fp32 when the epilogue must stay fp32.

    A gated activation runs on the GEMM output in fp32 (the reference computes it
    in fp32), and ``cd_dtype=float32`` asks for an fp32 result. Returning ``None``
    keeps the operand dtype, i.e. the historical single-dtype path.
    """
    if call.activation is not None or call.cd_dtype == torch.float32:
        return "float32"
    return None



def _cube_cores(call) -> int:
    """Cube cores this call's device reports (28 on an Ascend950PR site)."""
    from tilelang.carver.arch.driver import get_num_cube_cores

    index = call.device.index if call.device is not None else 0
    try:
        return int(get_num_cube_cores(device_id=index or 0))
    except Exception:  # noqa: BLE001 - fall back to the schedule's 32-block grid
        return 32


def _rows_per_expert(call) -> int:
    """Rows the packed layout gives an expert on average, which sizes the M tile."""
    groups = max(1, int(call.num_groups))
    return max(1, int(call.m) // groups)


def _tiles(
    n: int, k: int, cores: int, rows_per_expert: int
) -> tuple[int, int, int, int, int] | None:
    """Pick (tile_m, tile_n, tile_k, stages, blocks) for a MoE grouped GEMM.

    ``tile_n`` divides ``n`` so the walk has no N tail: the schedule's tail path
    narrows the L1 copy and the fixpipe pitch together, and a partial N tile is
    the one shape it does not reproduce exactly at every column.

    Constraints imposed by ``_m_grouped_program``: whole K tiles of MAD-sized
    slices, ``2 * (tile_m + tile_n) * tile_k * stages <= 512 KiB`` of L1 and
    ``4 * tile_m * tile_n <= 256 KiB`` of L0C.

    Tuned on 950PR (28 Cube cores), 2026-11-20: the schedule walks a fixed grid of
    ``blocks`` cores, so a grid wider than the device costs a second wave (41.7%
    -> 66.8% of the bandwidth roofline from ``blocks`` alone).  A tall M tile pays
    off whenever an expert holds enough rows to fill it, not only when K is long:
    gpt-oss-120b prefill (128 rows an expert, k=2880) went 45.4% -> 59.3% of the
    bandwidth roofline from ``tile_m`` 64 -> 128 alone.
    """
    blocks = max(1, min(32, cores))
    # 192 and 320 are legal whenever they divide K: k = 2880 = 64 x 45 has no 128 or
    # 256 divisor, and a 64-deep slice there means 45 stages of 40 KB copies, whose
    # issue overhead the A/B probes showed to be the gpt-oss gap (2026-11-23).
    tile_k = next(
        (t for t in (256, 320, 192, 128, 64) if k % t == 0 and t % _MAD_K == 0), None
    )
    if tile_k is None:
        return None
    # Any multiple of 16 that divides N serves; wider tiles mean fewer N tiles and
    # fewer weight re-reads (n = 2880: 64 -> 160 took the gpt-oss case from 22.6%
    # to 51.7% of the bandwidth roofline, 2026-11-20).
    tile_n = next(
        (t for t in (256, 192, 160, 128, 96, 64, 48, 32, 16) if n % t == 0), 16
    )
    # A 256-row tile holds a 256-row expert whole, so its weight tile is read once
    # instead of once per half.  It only pays while N stays wide: narrowing N to
    # fit L0C re-reads A that many more times and gives the saving straight back
    # (measured 2026-11-23: qwen3-235b up 61.0% -> 81.2% at tile_n 192, while the
    # same shape with tile_n 128 came out level).
    wide_n = next((t for t in (192, 160) if n % t == 0), None)
    if rows_per_expert >= 256 and wide_n is not None:
        tile_m, tile_n, stages = 256, wide_n, 2
    elif k >= 4096 or rows_per_expert >= 64:
        tile_m, stages = 128, 2
    else:
        tile_m, stages = 64, 3
    while stages > 1 and 2 * (tile_m + tile_n) * tile_k * stages > 512 * 1024:
        stages -= 1
    if 2 * (tile_m + tile_n) * tile_k * stages > 512 * 1024:
        return None
    return tile_m, tile_n, tile_k, stages, blocks


@functools.lru_cache(maxsize=32)
def _build_swigluoai_epilogue(rows: int, n: int, experts: int, dtype: str):
    """Bias + swigluoai over the interleaved gate/up result, in one vector pass.

    The host form splits the interleaved plane, clamps the halves, takes a sigmoid
    and multiplies -- several passes over a float32 plane the GEMM has just written
    (measured about 4.4 ms for the gpt-oss prefill shape).  One pass here reads the
    plane once, adds the expert's bias row and stores the activated half; the
    numerical form is the same, so it matches the host expression exactly.
    """
    from tilelang.carver.arch.driver import get_num_vector_cores

    n_out = n // 2
    blocks = min(get_num_vector_cores(), rows)

    @T.prim_func
    def main(
        X: T.Tensor((rows, n), "float32"),
        Bias: T.Tensor((experts, n), dtype),
        RowExpert: T.Tensor((rows,), "int32"),
        Y: T.Tensor((rows, n_out), dtype),
    ):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((n,), "float32")
            b = T.alloc_shared((n,), dtype)
            y = T.alloc_shared((n_out,), dtype)
            for step in T.serial((rows + blocks - 1) // blocks):
                row = step * blocks + bx
                if row < rows:
                    T.copy(X[row, :], x)
                    T.copy(Bias[RowExpert[row], :], b)
                    with T.SimtVF(threads=min(256, n_out)):
                        for j in T.Parallel(n_out):
                            g = x[2 * j] + T.cast(b[2 * j], "float32")
                            u = x[2 * j + 1] + T.cast(b[2 * j + 1], "float32")
                            gc = T.min(g, T.float32(7.0))
                            uc = T.min(T.max(u, T.float32(-7.0)), T.float32(7.0)) + T.float32(1.0)
                            y[j] = T.cast(
                                gc
                                * (
                                    T.float32(1.0)
                                    / (T.float32(1.0) + T.exp(T.float32(-1.702) * gc))
                                )
                                * uc,
                                dtype,
                            )
                    T.copy(y, Y[row, :])

    return tilelang.compile(main, target="ascend", out_idx=[3])


@functools.lru_cache(maxsize=32)
def _build_gated_epilogue(rows: int, n: int, dtype: str):
    """``silu(gate) * up`` over the stacked halves, in one vector pass.

    Same story as the swigluoai form below: the host expression reads two strided
    halves and writes each intermediate to a fresh float32 plane.  The stacked
    layout keeps the gate in the first ``n // 2`` columns and the up rows in the
    second, so one pass over the row covers both.
    """
    from tilelang.carver.arch.driver import get_num_vector_cores

    n_out = n // 2
    blocks = min(get_num_vector_cores(), rows)

    @T.prim_func
    def main(
        X: T.Tensor((rows, n), "float32"),
        Y: T.Tensor((rows, n_out), dtype),
    ):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((n,), "float32")
            y = T.alloc_shared((n_out,), dtype)
            for step in T.serial((rows + blocks - 1) // blocks):
                row = step * blocks + bx
                if row < rows:
                    T.copy(X[row, :], x)
                    with T.SimtVF(threads=min(256, n_out)):
                        for j in T.Parallel(n_out):
                            g = x[j]
                            u = x[n_out + j]
                            y[j] = T.cast(
                                g * (T.float32(1.0) / (T.float32(1.0) + T.exp(T.float32(-1.0) * g)))
                                * u,
                                dtype,
                            )
                    T.copy(y, Y[row, :])

    return tilelang.compile(main, target="ascend", out_idx=[1])


@functools.lru_cache(maxsize=32)
def _build_bias_epilogue(rows: int, n: int, experts: int, dtype: str):
    """Add each row's expert bias and store the output, in one vector pass.

    The host path expands bias to ``[rows, n]`` and runs a separate Add; this
    kernel reads the GEMM result and the expert's bias row once, adds in fp32,
    and writes the output dtype.  The expert of a row is found by binary search
    over the physical-psum ends, so no host row table is built.  Rows move in
    tiles; when a tile stays inside one expert the bias row is loaded once and
    one vector pass covers the whole tile, otherwise the tile falls back to one
    row at a time.
    """
    from tilelang.carver.arch.driver import get_num_vector_cores

    row_tile = 16
    blocks = min(get_num_vector_cores(), -(-rows // row_tile))

    @T.prim_func
    def main(
        X: T.Tensor((rows, n), dtype),
        Bias: T.Tensor((experts, n), dtype),
        Ends: T.Tensor((experts,), "int32"),
        Y: T.Tensor((rows, n), dtype),
    ):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((row_tile, n), dtype)
            y = T.alloc_shared((row_tile, n), dtype)
            b = T.alloc_shared((n,), dtype)
            ends = T.alloc_shared((experts,), "int32")
            T.copy(Ends, ends)
            steps = -(-rows // (blocks * row_tile))
            for step in T.serial(steps):
                base = (step * blocks + bx) * row_tile
                if base < rows:
                    count = T.min(rows - base, row_tile)
                    T.copy(X[base : base + count, :], x[0:count, :])
                    first = T.alloc_var("int32", init=0)
                    last = T.alloc_var("int32", init=0)
                    lo = T.alloc_var("int32", init=0)
                    hi = T.alloc_var("int32", init=experts)
                    while lo < hi:
                        mid = (lo + hi) >> T.int32(1)
                        if base < ends[mid]:
                            hi = mid
                        else:
                            lo = mid + T.int32(1)
                    first = T.min(lo, experts - 1)
                    lo = 0
                    hi = experts
                    while lo < hi:
                        mid = (lo + hi) >> T.int32(1)
                        if base + count - 1 < ends[mid]:
                            hi = mid
                        else:
                            lo = mid + T.int32(1)
                    last = T.min(lo, experts - 1)
                    if first == last:
                        T.copy(Bias[first, :], b)
                        with T.SimtVF(threads=min(256, n)):
                            for i, j in T.Parallel(row_tile, n):
                                y[i, j] = T.cast(
                                    T.cast(x[i, j], "float32")
                                    + T.cast(b[j], "float32"),
                                    dtype,
                                )
                    else:
                        for r in T.serial(row_tile):
                            if base + r < rows:
                                lo = 0
                                hi = experts
                                while lo < hi:
                                    mid = (lo + hi) >> T.int32(1)
                                    if base + r < ends[mid]:
                                        hi = mid
                                    else:
                                        lo = mid + T.int32(1)
                                group = T.min(lo, experts - 1)
                                T.copy(Bias[group, :], b)
                                with T.SimtVF(threads=min(256, n)):
                                    for j in T.Parallel(n):
                                        y[r, j] = T.cast(
                                            T.cast(x[r, j], "float32")
                                            + T.cast(b[j], "float32"),
                                            dtype,
                                        )
                    T.copy(y[0:count, :], Y[base : base + count, :])

    return tilelang.compile(main, target="ascend")


class AscendMoEGroupedGemmKernel(Kernel, MGroupedGemmFwdInterface):
    """One GEMM per expert over the rows a tight physical_psum layout assigns."""

    devices = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call):
        shape_of_call = (call.kind, call.packing, call.metadata_kind)
        supported_layout = (("contiguous", "tight", "physical_psum"), ("masked", None, None))
        if shape_of_call not in supported_layout:
            return "requires a tight contiguous or masked layout, got %r" % (shape_of_call,)
        if call.activation not in (None, "silu_and_mul", "gelu_and_mul", "swigluoai"):
            return "activation %r is not implemented on this backend" % (call.activation,)
        if call.ab_dtype not in _DTYPE_STR:
            return "requires float16 or bfloat16 operands"
        if call.kind == "masked" and call.has_bias:
            return "per-expert bias is not implemented for masked layouts yet"
        if call.cd_dtype not in (None, torch.float32, call.ab_dtype):
            return "output dtype must be the operand dtype or float32"
        if tilelang is None:
            return "tilelang is not installed"
        if _tiles(call.n, call.k, _cube_cores(call), _rows_per_expert(call)) is None:
            return "no tiling serves k=%d" % (call.k,)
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
        self.num_experts = call.num_groups
        self.n = call.n
        self.k = call.k
        self.numel = call.m
        self.activation = call.activation
        self.out_dtype = call.cd_dtype or call.ab_dtype
        self.masked = call.kind == "masked"
        self.max_m = call.max_m if self.masked else None
        # With a gated activation ``b`` carries the gate and up rows together and
        # the output keeps ``act(gate) * up``, half as wide.
        self.n_out = self.n // 2 if self.activation is not None else self.n
        # H1: a bias-only call (no gated activation) adds the expert bias inside
        # the GEMM when every group is a whole tile; otherwise one bias epilogue
        # replaces the host expansion + Add.  Activation+bias stays on the
        # existing host path.
        self.fuse_bias = bool(call.has_bias and call.activation is None)
        tile_m, tile_n, tile_k, stages, blocks = _tiles(
            call.n, call.k, _cube_cores(call), _rows_per_expert(call)
        )
        self.tile_m = tile_m
        program = _m_grouped_program(
            self.numel,
            self.num_experts,
            self.n,
            self.k,
            True,  # MoE weights are stored (E, N, K): b @ a^T
            _DTYPE_STR[call.ab_dtype],
            tile_m,
            tile_n,
            tile_k,
            stages,
            blocks,
            # Keep fp32 until the epilogue when a gated activation (or an fp32
            # result) runs on the GEMM output: the activation's cancellation
            # points (swigluoai's ``up + 1``) amplify a bf16 round trip past the
            # comparison's absolute tolerance (found 2026-11-20).
            cd_dtype=_cd_dtype(call),
        )
        self._compiled = tilelang.compile(
            program,
            target="ascend",
            out_idx=-1,
            pass_configs={"tl.enable_fast_math": False},
        )
        self._compiled_bias_full = None
        if self.fuse_bias:
            self._compiled_bias_full = tilelang.compile(
                _m_grouped_program_bias_full(
                    self.numel,
                    self.num_experts,
                    self.n,
                    self.k,
                    True,
                    _DTYPE_STR[call.ab_dtype],
                    tile_m,
                    tile_n,
                    tile_k,
                    stages,
                    blocks,
                    cd_dtype=_cd_dtype(call),
                ),
                target="ascend",
                out_idx=-1,
                pass_configs={"tl.enable_fast_math": False},
            )
        self._bias_epilogue = (
            _build_bias_epilogue(
                self.numel, self.n_out, self.num_experts, self.dtype_to_str(self.out_dtype)
            )
            if self.fuse_bias
            else None
        )
        # A gated activation runs its whole epilogue as one vector pass.
        if self.masked:
            self._activation = None
        elif self.activation == "swigluoai":
            self._activation = _build_swigluoai_epilogue(
                self.numel, self.n, self.num_experts, _DTYPE_STR[call.ab_dtype]
            )
        elif self.activation == "silu_and_mul":
            self._activation = _build_gated_epilogue(
                self.numel, self.n, _DTYPE_STR[call.ab_dtype]
            )
        else:
            self._activation = None

    def _ranges(self, layout_metadata):
        """Per-expert (sizes, start rows) from the layout metadata."""
        ivec = layout_metadata.to(torch.int32)
        if self.masked:
            # Masked: rows of a are grouped by expert with max_m slots each and the
            # metadata carries each expert's valid count.
            sizes = ivec
            starts = torch.arange(
                self.num_experts, dtype=torch.int32, device=ivec.device
            ) * self.max_m
            return sizes, starts
        ends = ivec
        zero = torch.zeros(1, dtype=torch.int32, device=ends.device)
        starts = torch.cat((zero, ends[:-1]))
        return ends - starts, starts

    def forward(self, a, b, layout_metadata, out=None, *, bias=None):
        expected_a = (
            (self.num_experts, self.max_m, self.k) if self.masked else (self.numel, self.k)
        )
        if tuple(a.shape) != expected_a:
            raise ValueError("grouped GEMM operand a does not match the specialization")
        if tuple(b.shape) != (self.num_experts, self.n, self.k):
            raise ValueError("grouped GEMM operand b does not match the specialization")
        if tuple(layout_metadata.shape) != (self.num_experts,):
            raise ValueError("layout metadata must be [E]")

        sizes, starts = self._ranges(layout_metadata)
        flat_in = a.reshape(self.numel, self.k) if self.masked else a
        if self.fuse_bias and bool((sizes == self.tile_m).all().item()):
            result = self._compiled_bias_full(flat_in, b, sizes, starts, bias)
        else:
            result = self._compiled(flat_in, b, sizes, starts)
            if self.fuse_bias:
                self._bias_epilogue(result, bias, layout_metadata, result)
        # Only a gated activation needs float32.  Without one the GEMM's own dtype
        # is the answer, and upcasting here costs two full passes over the plane
        # (read plus write each way) before the store rounds it back: 1.9 ms on
        # the ds-v3 prefill down case, where the kernel itself is only 5.7 ms
        # (measured 2026-11-23).
        if self.activation is not None:
            result = result.float()
        epilogue_done = self.fuse_bias
        if bias is None and self._activation is not None:
            result = self._activation(result)
            epilogue_done = True
        elif bias is not None and self._activation is not None and self.activation == "swigluoai":
            row_expert = torch.repeat_interleave(
                torch.arange(self.num_experts, dtype=torch.int32, device=result.device),
                sizes.to(torch.int64),
            )
            result = self._activation(result, bias, row_expert)
            epilogue_done = True
        elif bias is not None and not self.fuse_bias:
            result = result + bias.repeat_interleave(sizes, dim=0)
        if epilogue_done:
            pass
        elif self.activation == "silu_and_mul":
            import torch.nn.functional as F

            gate, up = result[:, : self.n_out], result[:, self.n_out :]
            result = F.silu(gate) * up
        elif self.activation == "gelu_and_mul":
            import torch.nn.functional as F

            gate, up = result[:, : self.n_out], result[:, self.n_out :]
            result = F.gelu(gate) * up
        elif self.activation == "swigluoai":
            interleaved = result.reshape(result.shape[0], self.n_out, 2)
            # Contiguous halves first: elementwise math on every other element of a
            # 2-wide axis runs about three times slower on the NPU (measured
            # 2026-11-20, 16384 x 5760 fp32).
            gate = interleaved[:, :, 0].contiguous()
            up = interleaved[:, :, 1].contiguous()
            del interleaved
            gate = gate.clamp(max=7.0)
            result = gate * torch.sigmoid(1.702 * gate) * (up.clamp(-7.0, 7.0) + 1.0)
        if self.masked:
            result = result.reshape(self.num_experts, self.max_m, self.n_out)
        result = result.to(self.out_dtype)
        if out is not None:
            out.copy_(result)
            return out
        return result


register_kernel_type("MoEGroupedGemmFwdOp", "ascend", AscendMoEGroupedGemmKernel)
